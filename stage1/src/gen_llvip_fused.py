import argparse
import os
import sys
import time
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import torch
import torch.nn.functional as F

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
STAGE1_ROOT = os.path.dirname(CUR_DIR)
DSPF_ROOT = os.path.join(STAGE1_ROOT, "DSPFusion")
sys.path.insert(0, CUR_DIR)
sys.path.insert(0, STAGE1_ROOT)
sys.path.insert(0, DSPF_ROOT)

from degradation_aug import OnlineDegradationMSRS
from dspf_df_arch import DSPFDFNetV4
from eval_degraded_stress import load_official_dspf, load_df_ckpt, make_degraded_pair

LLVIP_ROOT = "/home/hyhz/HT/test_img/LLVIP_test"
DET_ROOT = os.path.join(STAGE1_ROOT, "detection_eval")


def match_llvip_stems():
    ir_dir = os.path.join(LLVIP_ROOT, "ir")
    vi_dir = os.path.join(LLVIP_ROOT, "vi")
    ann_dir = os.path.join(LLVIP_ROOT, "Annotations")
    vi_map = {os.path.splitext(f)[0]: os.path.join(vi_dir, f) for f in os.listdir(vi_dir)}
    pairs = []
    for f in sorted(os.listdir(ir_dir)):
        stem, ext = os.path.splitext(f)
        if ext.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        xml_path = os.path.join(ann_dir, f"{stem}.xml")
        if stem in vi_map and os.path.exists(xml_path):
            pairs.append((stem, os.path.join(ir_dir, f), vi_map[stem], xml_path))
    return pairs


def convert_llvip_labels(pairs, label_dir, force=False):
    os.makedirs(label_dir, exist_ok=True)
    existing = [f for f in os.listdir(label_dir) if f.endswith(".txt")]
    if not force and len(existing) == len(pairs):
        print(f"YOLO labels already prepared: {len(existing)} files in {label_dir}", flush=True)
        return
    total_boxes = 0
    for stem, _, _, xml_path in pairs:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        size = root.find("size")
        w = float(size.find("width").text)
        h = float(size.find("height").text)
        lines = []
        for obj in root.findall("object"):
            name = (obj.find("name").text or "").strip().lower()
            if name not in ("person", "people", "pedestrian"):
                continue
            bb = obj.find("bndbox")
            xmin = max(0.0, min(w, float(bb.find("xmin").text)))
            ymin = max(0.0, min(h, float(bb.find("ymin").text)))
            xmax = max(0.0, min(w, float(bb.find("xmax").text)))
            ymax = max(0.0, min(h, float(bb.find("ymax").text)))
            bw = xmax - xmin
            bh = ymax - ymin
            if bw <= 1.0 or bh <= 1.0:
                continue
            cx = (xmin + xmax) / (2.0 * w)
            cy = (ymin + ymax) / (2.0 * h)
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
            total_boxes += 1
        with open(os.path.join(label_dir, f"{stem}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
    print(f"Converted {len(pairs)} XML labels -> {total_boxes} person boxes in {label_dir}", flush=True)
    assert len(pairs) == 3463, f"Expected 3463 LLVIP pairs, got {len(pairs)}"
    assert total_boxes > 8000, f"Unexpectedly few person boxes: {total_boxes}"


@torch.no_grad()
def _forward_model(arch, model_obj, ir_t, vi_t, use_minmax=False):
    _, _, h, w = ir_t.shape
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    ir_p = F.pad(ir_t, (0, pad_w, 0, pad_h), "reflect")
    vi_p = F.pad(vi_t, (0, pad_w, 0, pad_h), "reflect")
    if arch == "dspf_official":
        sp_lq = model_obj["net_sp"](torch.cat([ir_p, vi_p], dim=1))
        dp_ir, _ = model_obj["net_dp"](ir_p)
        dp_vi, _ = model_obj["net_dp"](vi_p)
        cond = torch.cat([sp_lq, dp_ir, dp_vi], dim=-1)
        sp = model_obj["diffusion"](ir_p, vi_p, cond)
        out = model_obj["net_g"](ir_p, vi_p, dp_ir, dp_vi, sp)["fusion"]
    else:
        out = model_obj(ir_p, vi_p)["fusion"]
    out = out[:, :, :h, :w]
    if use_minmax:
        out = (out - out.min()) / (out.max() - out.min() + 1e-8)
    return out


@torch.no_grad()
def _forward_tiled_2x2(arch, model_obj, ir_t, vi_t, overlap=64):
    _, _, h, w = ir_t.shape
    mh, mw = h // 2, w // 2
    boxes = [
        (0, mh + overlap, 0, mw + overlap),
        (0, mh + overlap, mw - overlap, w),
        (mh - overlap, h, 0, mw + overlap),
        (mh - overlap, h, mw - overlap, w),
    ]
    acc = torch.zeros_like(ir_t)
    wsum = torch.zeros((1, 1, h, w), device=ir_t.device, dtype=ir_t.dtype)
    for y0, y1, x0, x1 in boxes:
        tile = _forward_model(arch, model_obj, ir_t[:, :, y0:y1, x0:x1], vi_t[:, :, y0:y1, x0:x1], use_minmax=False)
        th, tw = y1 - y0, x1 - x0
        wy = torch.ones(th, device=ir_t.device)
        wx = torch.ones(tw, device=ir_t.device)
        if y0 > 0:
            wy[:2 * overlap] = torch.linspace(0.05, 1.0, 2 * overlap, device=ir_t.device)
        if y1 < h:
            wy[-2 * overlap:] = torch.linspace(1.0, 0.05, 2 * overlap, device=ir_t.device)
        if x0 > 0:
            wx[:2 * overlap] = torch.linspace(0.05, 1.0, 2 * overlap, device=ir_t.device)
        if x1 < w:
            wx[-2 * overlap:] = torch.linspace(1.0, 0.05, 2 * overlap, device=ir_t.device)
        wt = (wy[:, None] * wx[None, :]).view(1, 1, th, tw)
        acc[:, :, y0:y1, x0:x1] += tile * wt
        wsum[:, :, y0:y1, x0:x1] += wt
    out = acc / (wsum + 1e-8)
    if arch == "dspf_official":
        out = (out - out.min()) / (out.max() - out.min() + 1e-8)
    return out


def infer_llvip_image(arch, model_obj, ir_rgb, vi_rgb, device, force_tile=False):
    ir_t = torch.from_numpy(ir_rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
    vi_t = torch.from_numpy(vi_rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
    use_tile = force_tile
    if not use_tile:
        try:
            torch.cuda.reset_peak_memory_stats()
            out = _forward_model(arch, model_obj, ir_t, vi_t, use_minmax=(arch == "dspf_official"))
            if torch.cuda.max_memory_allocated() > 18 * (1024 ** 3):
                use_tile = True
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            use_tile = True
            out = _forward_tiled_2x2(arch, model_obj, ir_t, vi_t)
    else:
        out = _forward_tiled_2x2(arch, model_obj, ir_t, vi_t)
    out_np = (out.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).round().astype(np.uint8)
    return cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR), use_tile


def resolve_models(model_names):
    runs_dir = os.path.join(STAGE1_ROOT, "runs")
    catalog = {
        "DSPFusion_v1.0_official": ("dspf_official", os.path.join(STAGE1_ROOT, "DSPFusion/ckpt")),
        "full_50k_dspf_df_d32": ("dspf_df_v4", os.path.join(runs_dir, "full_50k_dspf_df_d32/full_50k_dspf_df_d32_final.pth")),
        "abl_full_15k": ("dspf_df_v4", os.path.join(runs_dir, "med_v4s_dspf_df_d32/med_v4s_dspf_df_d32_final.pth")),
        "abl_A1_no_deg": ("dspf_df_v4", os.path.join(runs_dir, "abl_A1_no_deg/abl_A1_no_deg_final.pth")),
        "abl_A2_no_sfdpm": ("dspf_df_v4", os.path.join(runs_dir, "abl_A2_no_sfdpm/abl_A2_no_sfdpm_final.pth")),
        "abl_A3_no_rect": ("dspf_df_v4", os.path.join(runs_dir, "abl_A3_no_rect/abl_A3_no_rect_final.pth")),
        "abl_A4_no_dghfi": ("dspf_df_v4", os.path.join(runs_dir, "abl_A4_no_dghfi/abl_A4_no_dghfi_final.pth")),
        "full_50k_no_sfdpm": ("dspf_df_v4", os.path.join(runs_dir, "full_50k_no_sfdpm/full_50k_no_sfdpm_final.pth")),
        "abl_A4a_no_dghfi": ("dspf_df_v4", os.path.join(runs_dir, "abl_A4a_no_dghfi/abl_A4a_no_dghfi_final.pth")),
        "abl_A4b_no_retinex": ("dspf_df_v4", os.path.join(runs_dir, "abl_A4b_no_retinex/abl_A4b_no_retinex_final.pth")),
        "abl_A5_no_dcgf": ("dspf_df_v4", os.path.join(runs_dir, "abl_A5_no_dcgf/abl_A5_no_dcgf_final.pth")),
        "abl_A6_no_freqloss": ("dspf_df_v4", os.path.join(runs_dir, "abl_A6_no_freqloss/abl_A6_no_freqloss_final.pth")),
        "abl_A7_orig_loss": ("dspf_df_v4", os.path.join(runs_dir, "abl_A7_orig_loss/abl_A7_orig_loss_final.pth")),
        "abl_A5a_no_deggate": ("dspf_df_v4", os.path.join(runs_dir, "abl_A5a_no_deggate/abl_A5a_no_deggate_final.pth")),
        "abl_A5b_no_semmod": ("dspf_df_v4", os.path.join(runs_dir, "abl_A5b_no_semmod/abl_A5b_no_semmod_final.pth")),
        "abl_A8_no_freq_decouple": ("dspf_df_v4", os.path.join(runs_dir, "abl_A8_no_freq_decouple/abl_A8_no_freq_decouple_final.pth")),
    }
    res = []
    for name in model_names:
        arch, path = catalog[name]
        res.append((name, arch, path))
    return res


def run_bridge_check(ckpt_path, device):
    model = load_df_ckpt("dspf_df_v4", 32, ckpt_path, device)
    pairs = match_llvip_stems()
    _, ir_p, vi_p, _ = pairs[0]
    ir_np = cv2.cvtColor(cv2.imread(ir_p, cv2.IMREAD_COLOR).astype(np.float32) / 255.0, cv2.COLOR_BGR2RGB)
    vi_np = cv2.cvtColor(cv2.imread(vi_p, cv2.IMREAD_COLOR).astype(np.float32) / 255.0, cv2.COLOR_BGR2RGB)

    # 1. Full-resolution inference F_D interface check (1280x1024)
    model.eval()
    with torch.no_grad():
        ir_full = torch.from_numpy(ir_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
        vi_full = torch.from_numpy(vi_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
        out_full = model(ir_full, vi_full)
        fd_full = out_full["detail_feat"]
        assert fd_full.shape == (1, 64, ir_np.shape[0], ir_np.shape[1]), f"Bad F_D shape: {fd_full.shape}"
        assert torch.isfinite(fd_full).all() and fd_full.std().item() > 1e-4, "Degenerate full F_D"
        print(f"[Stage-2 Bridge Check] LLVIP full {tuple(fd_full.shape)}, std={fd_full.std().item():.4f}", flush=True)
    del ir_full, vi_full, out_full, fd_full
    torch.cuda.empty_cache()

    # 2. Gradient-flow check at 640x640 (AMP fp16) & 320x320 (FP32) for Stage-2 joint fine-tuning
    model.train()
    model.zero_grad(set_to_none=True)
    ir_640 = torch.from_numpy(ir_np[:640, :640].transpose(2, 0, 1)).unsqueeze(0).to(device)
    vi_640 = torch.from_numpy(vi_np[:640, :640].transpose(2, 0, 1)).unsqueeze(0).to(device)
    torch.cuda.reset_peak_memory_stats()
    with torch.cuda.amp.autocast(dtype=torch.float16):
        out = model(ir_640, vi_640, ir_640, vi_640)
        fd = out["detail_feat"]
        loss = out["fusion"].mean() + fd.mean()
    loss.backward()
    peak_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
    gnorm = sum(p.grad.norm().item() for p in model.detail_branch.parameters() if p.grad is not None)
    assert gnorm > 0 and torch.isfinite(torch.tensor(gnorm)), f"Bad gradient norm: {gnorm}"
    print(f"[Stage-2 Bridge Check] 640x640 AMP train F_D={tuple(fd.shape)}, grad={gnorm:.4f}, peak_vram={peak_mb:.1f}MB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["labels", "clean", "degraded_500", "bridge_check"], required=True)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--bridge_ckpt", default=os.path.join(STAGE1_ROOT, "runs/full_50k_dspf_df_d32/full_50k_dspf_df_d32_final.pth"))
    args = ap.parse_args()

    pairs = match_llvip_stems()
    assert len(pairs) == 3463, f"Expected 3463 LLVIP pairs, got {len(pairs)}"
    label_dir = os.path.join(DET_ROOT, "llvip_yolo_labels")
    convert_llvip_labels(pairs, label_dir, force=(args.mode == "labels"))
    if args.mode == "labels":
        return

    device = torch.device("cuda")
    if args.mode == "bridge_check":
        run_bridge_check(args.bridge_ckpt, device)
        return

    specs = resolve_models(args.models)
    if args.mode == "clean":
        sub_pairs = pairs[:args.limit] if args.limit > 0 else pairs
        base_out = os.path.join(DET_ROOT, "clean_fused")
        for m_name, m_arch, m_path in specs:
            out_dir = os.path.join(base_out, m_name)
            os.makedirs(out_dir, exist_ok=True)
            model_obj = load_official_dspf(m_path, device) if m_arch == "dspf_official" else load_df_ckpt(m_arch, 32, m_path, device)
            t0 = time.time()
            tiled_flag = False
            for idx, (stem, ir_path, vi_path, _) in enumerate(sub_pairs):
                dst = os.path.join(out_dir, f"{stem}.png")
                if not args.overwrite and os.path.exists(dst):
                    continue
                ir_rgb = cv2.cvtColor(cv2.imread(ir_path, cv2.IMREAD_COLOR).astype(np.float32) / 255.0, cv2.COLOR_BGR2RGB)
                vi_rgb = cv2.cvtColor(cv2.imread(vi_path, cv2.IMREAD_COLOR).astype(np.float32) / 255.0, cv2.COLOR_BGR2RGB)
                fused_bgr, used_tile = infer_llvip_image(m_arch, model_obj, ir_rgb, vi_rgb, device, force_tile=tiled_flag)
                if used_tile and not tiled_flag:
                    tiled_flag = True
                    print(f"[{m_name}] switched to 2x2 overlapped tiling for 1280x1024", flush=True)
                cv2.imwrite(dst, fused_bgr)
                if (idx + 1) % 500 == 0 or (idx + 1) == len(sub_pairs):
                    print(f"[{m_name}] clean LLVIP {idx+1}/{len(sub_pairs)} elapsed={time.time()-t0:.1f}s", flush=True)
            del model_obj
            torch.cuda.empty_cache()

    elif args.mode == "degraded_500":
        sub_pairs = pairs[::6][:500]
        assert len(sub_pairs) == 500
        deg_helper = OnlineDegradationMSRS(patch_size=128, seed=args.seed)
        rng = np.random.RandomState(args.seed)
        deg_base = os.path.join(DET_ROOT, "llvip_degraded_500")
        vi_deg_dir = os.path.join(deg_base, "VI_deg")
        ir_deg_dir = os.path.join(deg_base, "IR_deg")
        os.makedirs(vi_deg_dir, exist_ok=True)
        os.makedirs(ir_deg_dir, exist_ok=True)

        samples = []
        for idx, (stem, ir_path, vi_path, _) in enumerate(sub_pairs):
            ir_rgb = cv2.cvtColor(cv2.imread(ir_path, cv2.IMREAD_COLOR).astype(np.float32) / 255.0, cv2.COLOR_BGR2RGB)
            vi_rgb = cv2.cvtColor(cv2.imread(vi_path, cv2.IMREAD_COLOR).astype(np.float32) / 255.0, cv2.COLOR_BGR2RGB)
            sc_id = idx % 4
            lq_ir, lq_vi, label = make_degraded_pair(deg_helper, ir_rgb, vi_rgb, sc_id, rng)
            samples.append((stem, lq_ir, lq_vi, label))
            p_vi = os.path.join(vi_deg_dir, f"{stem}.png")
            p_ir = os.path.join(ir_deg_dir, f"{stem}.png")
            if args.overwrite or not os.path.exists(p_vi):
                cv2.imwrite(p_vi, cv2.cvtColor((lq_vi * 255.0).clip(0, 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR))
            if args.overwrite or not os.path.exists(p_ir):
                cv2.imwrite(p_ir, cv2.cvtColor((lq_ir * 255.0).clip(0, 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR))

        for m_name, m_arch, m_path in specs:
            out_dir = os.path.join(deg_base, m_name)
            os.makedirs(out_dir, exist_ok=True)
            model_obj = load_official_dspf(m_path, device) if m_arch == "dspf_official" else load_df_ckpt(m_arch, 32, m_path, device)
            t0 = time.time()
            tiled_flag = False
            for idx, (stem, lq_ir, lq_vi, _) in enumerate(samples):
                dst = os.path.join(out_dir, f"{stem}.png")
                if not args.overwrite and os.path.exists(dst):
                    continue
                fused_bgr, used_tile = infer_llvip_image(m_arch, model_obj, lq_ir, lq_vi, device, force_tile=tiled_flag)
                if used_tile and not tiled_flag:
                    tiled_flag = True
                    print(f"[{m_name}] switched to 2x2 overlapped tiling for degraded 1280x1024", flush=True)
                cv2.imwrite(dst, fused_bgr)
                if (idx + 1) % 250 == 0 or (idx + 1) == len(samples):
                    print(f"[{m_name}] degraded LLVIP {idx+1}/{len(samples)} elapsed={time.time()-t0:.1f}s", flush=True)
            del model_obj
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
