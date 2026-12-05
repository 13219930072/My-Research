import os
import sys
import time
import argparse
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
STAGE1_ROOT = os.path.dirname(CUR_DIR)
DSPF_ROOT = os.path.join(STAGE1_ROOT, "DSPFusion")
sys.path.insert(0, CUR_DIR)
sys.path.insert(0, STAGE1_ROOT)
sys.path.insert(0, DSPF_ROOT)

from degradation_aug import OnlineDegradationMSRS
from dspf_df_arch import DSPFDFNet, DSPFDFNetV2, DSPFDFNetV4
from eval_unified import match_dataset_pairs, evaluate_folder, TEST_ROOT
from train_fast_compare import build_dspf_baseline


def load_official_dspf(ckpt_dir, device):
    m = build_dspf_baseline(device)
    mapping = {
        "net_dp": os.path.join(ckpt_dir, "net_dp.pth"),
        "net_sp": os.path.join(ckpt_dir, "net_sp.pth"),
        "net_g": os.path.join(ckpt_dir, "net_g.pth"),
        "net_dm": os.path.join(ckpt_dir, "net_dm.pth"),
    }
    for name, path in mapping.items():
        sd = torch.load(path, map_location=device)
        if isinstance(sd, dict) and "params" in sd:
            sd = sd["params"]
        sd = {k: v for k, v in sd.items() if "total_ops" not in k and "total_params" not in k}
        m[name].load_state_dict(sd, strict=True)
        m[name].eval()
    m["diffusion"].eval()
    return m


def load_baseline_ckpt(ckpt_path, device):
    m = build_dspf_baseline(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    for k in ["net_dp", "net_sp", "net_g", "net_dm"]:
        m[k].load_state_dict(ckpt[k])
        m[k].eval()
    m["diffusion"].eval()
    return m


def load_df_ckpt(arch, dim, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    if arch in ("dspf_df_v4", "dspf_df_v5"):
        arch_kwargs = dict(ckpt.get("arch_kwargs", {}))
        if not arch_kwargs and arch == "dspf_df_v5":
            arch_kwargs = {"use_stripe_gate": True}
        dim = ckpt.get("dim", dim)
        model = DSPFDFNetV4(dim=dim, num_blocks=(1, 2, 2, 2), heads=(1, 2, 4, 4), **arch_kwargs).to(device)
    elif arch == "dspf_df_v1":
        model = DSPFDFNet(dim=dim, num_blocks=(1, 2, 2, 2), heads=(1, 2, 4, 4)).to(device)
    else:
        model = DSPFDFNetV2(dim=dim, num_blocks=(1, 2, 2, 2), heads=(1, 2, 4, 4)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


@torch.no_grad()
def infer_single(arch, model_obj, ir_np, vi_np, device, use_minmax=False):
    ir_t = torch.from_numpy(ir_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
    vi_t = torch.from_numpy(vi_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
    _, _, h, w = ir_t.shape
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    ir_p = F.pad(ir_t, (0, pad_w, 0, pad_h), "reflect")
    vi_p = F.pad(vi_t, (0, pad_w, 0, pad_h), "reflect")

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if arch in ("dspf_official", "dspf_baseline", "dspf_baseline_aligned"):
        sp_lq = model_obj["net_sp"](torch.cat([ir_p, vi_p], dim=1))
        dp_ir, _ = model_obj["net_dp"](ir_p)
        dp_vi, _ = model_obj["net_dp"](vi_p)
        cond = torch.cat([sp_lq, dp_ir, dp_vi], dim=-1)
        sp = model_obj["diffusion"](ir_t, vi_t, cond)
        out = model_obj["net_g"](ir_p, vi_p, dp_ir, dp_vi, sp)["fusion"]
    else:
        out = model_obj(ir_p, vi_p)["fusion"]
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    if use_minmax:
        out = (out - out.min()) / (out.max() - out.min() + 1e-8)
    out = out[:, :, :h, :w]
    out_np = (out.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).round().astype(np.uint8)
    return cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR), dt


def make_degraded_pair(deg_helper, ir_rgb, vi_rgb, scenario_id, rng):
    """Apply fixed physical degradation in-memory; source files on disk are never modified."""
    if scenario_id == 0:
        # Scenario 0: Low-light VI + Clean IR
        lq_vi, _ = deg_helper._degrade_vi(vi_rgb, is_night=False, rng=rng, forced_deg=1)
        lq_ir = ir_rgb.copy()
        label = "S0_LowLight_VI"
    elif scenario_id == 1:
        # Scenario 1: Local Strong Glare VI + Thermal Noise IR
        lq_vi, _ = deg_helper._degrade_vi(vi_rgb, is_night=True, rng=rng, forced_deg=2)
        lq_ir, _ = deg_helper._degrade_ir(ir_rgb, rng=rng, forced_deg=1)
        label = "S1_Glare_Noise"
    elif scenario_id == 2:
        # Scenario 2: Atmospheric Haze/Rain VI + Clean IR
        lq_vi, _ = deg_helper._degrade_vi(vi_rgb, is_night=False, rng=rng, forced_deg=3)
        lq_ir = ir_rgb.copy()
        label = "S2_HazeRain_VI"
    else:
        # Scenario 3: Low-light + Blur VI + Stripe Noise IR
        v1, _ = deg_helper._degrade_vi(vi_rgb, is_night=True, rng=rng, forced_deg=1)
        lq_vi, _ = deg_helper._degrade_vi(v1, is_night=True, rng=rng, forced_deg=4)
        lq_ir, _ = deg_helper._degrade_ir(ir_rgb, rng=rng, forced_deg=2)
        label = "S3_DarkBlur_Stripe"
    return lq_ir, lq_vi, label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official_ckpt_dir", default="")
    ap.add_argument("--aligned_ckpt", default="")
    ap.add_argument("--df_arch", choices=["dspf_df_v1", "dspf_df_v2", "dspf_df_v3", "dspf_df_v4", "dspf_df_v5"], required=True)
    ap.add_argument("--df_dim", type=int, default=32)
    ap.add_argument("--df_ckpt", required=True)
    ap.add_argument("--df_name", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--vis_dir", default="")
    ap.add_argument("--eval_single_df", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cuda")
    deg_helper = OnlineDegradationMSRS(patch_size=128, seed=args.seed)
    rng = np.random.RandomState(args.seed)

    pairs = match_dataset_pairs(os.path.join(TEST_ROOT, "FMB"))
    assert len(pairs) == 280, f"Expected 280 FMB pairs, got {len(pairs)}"

    # Pre-build deterministic degraded FMB pairs in memory once so all models see identical inputs.
    degraded_samples = []
    vis_picks = {}
    for idx, (stem, ir_path, vi_path) in enumerate(pairs):
        ir_bgr = cv2.imread(ir_path, cv2.IMREAD_COLOR).astype(np.float32) / 255.0
        vi_bgr = cv2.imread(vi_path, cv2.IMREAD_COLOR).astype(np.float32) / 255.0
        ir_rgb = cv2.cvtColor(ir_bgr, cv2.COLOR_BGR2RGB)
        vi_rgb = cv2.cvtColor(vi_bgr, cv2.COLOR_BGR2RGB)
        sc_id = idx % 4
        lq_ir, lq_vi, label = make_degraded_pair(deg_helper, ir_rgb, vi_rgb, sc_id, rng)
        degraded_samples.append((stem, lq_ir, lq_vi, label))
        if sc_id not in vis_picks:
            vis_picks[sc_id] = idx

    if args.eval_single_df:
        models = [
            (args.df_name, args.df_arch, load_df_ckpt(args.df_arch, args.df_dim, args.df_ckpt, device), False),
        ]
    else:
        assert args.official_ckpt_dir and args.aligned_ckpt, "official_ckpt_dir and aligned_ckpt required unless --eval_single_df"
        models = [
            ("DSPFusion_v1.0_official", "dspf_official", load_official_dspf(args.official_ckpt_dir, device), True),
            ("fast_baseline_aligned", "dspf_baseline_aligned", load_baseline_ckpt(args.aligned_ckpt, device), True),
            (args.df_name, args.df_arch, load_df_ckpt(args.df_arch, args.df_dim, args.df_ckpt, device), False),
        ]

    os.makedirs(args.out_dir, exist_ok=True)
    if args.vis_dir and not args.eval_single_df:
        os.makedirs(args.vis_dir, exist_ok=True)
    all_rows = []
    vis_outputs = {idx: {} for idx in vis_picks.values()}

    for m_name, m_arch, m_obj, use_minmax in models:
        m_root = os.path.join(args.out_dir, m_name)
        fmb_out = os.path.join(m_root, "FMB")
        os.makedirs(fmb_out, exist_ok=True)
        t_sum = 0.0
        for idx, (stem, lq_ir, lq_vi, _) in enumerate(degraded_samples):
            fused_bgr, dt = infer_single(m_arch, m_obj, lq_ir, lq_vi, device, use_minmax=use_minmax)
            t_sum += dt
            cv2.imwrite(os.path.join(fmb_out, f"{stem}.png"), fused_bgr)
            if idx in vis_outputs:
                vis_outputs[idx][m_name] = fused_bgr
        tmp_csv = os.path.join(args.out_dir, f"{m_name}_fmb_deg.csv")
        df_m = evaluate_folder(
            m_root, m_name, tmp_csv,
            datasets=["FMB"],
            timing={"FMB": t_sum / len(degraded_samples)},
            workers=args.workers,
        )
        all_rows.append(df_m[df_m["Dataset"] == "FMB"])

    summary = pd.concat(all_rows, ignore_index=True)
    summary["Dataset"] = "FMB-Degraded"
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    summary.to_csv(args.out_csv, index=False)
    print(f"\n=== FMB-Degraded (280 pairs, seed={args.seed}) Summary ===", flush=True)
    print(summary.to_string(index=False), flush=True)

    # Save 4 visual strips: [Deg_VI | Deg_IR | DSPF_official | Aligned_Base | DSPF_DF_winner]
    if args.vis_dir and not args.eval_single_df:
        for sc_id, idx in vis_picks.items():
            stem, lq_ir, lq_vi, label = degraded_samples[idx]
            vi_bgr = cv2.cvtColor((lq_vi * 255.0).clip(0, 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
            ir_bgr = cv2.cvtColor((lq_ir * 255.0).clip(0, 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
            panels = [
                vi_bgr,
                ir_bgr,
                vis_outputs[idx]["DSPFusion_v1.0_official"],
                vis_outputs[idx]["fast_baseline_aligned"],
                vis_outputs[idx][args.df_name],
            ]
            strip = np.concatenate(panels, axis=1)
            cv2.imwrite(os.path.join(args.vis_dir, f"{label}_{stem}.png"), strip)
        print(f"Saved 4 visual comparison strips to {args.vis_dir}", flush=True)


if __name__ == "__main__":
    main()
