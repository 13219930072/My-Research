import argparse
import os
import sys
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
STAGE1_ROOT = os.path.dirname(CUR_DIR)
sys.path.insert(0, CUR_DIR)
sys.path.insert(0, STAGE1_ROOT)

from degradation_aug import OnlineDegradationMSRS
from eval_degraded_stress import load_df_ckpt, make_degraded_pair
from eval_p1_scenarios_ood import SCENARIOS_DEG, SCENARIOS_OOD, make_ood_pair
from eval_unified import TEST_ROOT, match_dataset_pairs


def _to_tensor(rgb_np, device):
    return torch.from_numpy(rgb_np.transpose(2, 0, 1)).unsqueeze(0).to(device)


def _norm_map(arr, q_low=1.0, q_high=99.0):
    lo = float(np.percentile(arr, q_low))
    hi = float(np.percentile(arr, q_high))
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _colorize(map_01, cmap=cv2.COLORMAP_TURBO):
    u8 = (np.clip(map_01, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return cv2.applyColorMap(u8, cmap)


def _rgb_to_bgr_u8(rgb_np):
    u8 = (np.clip(rgb_np, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)


def _add_header(panel, text, h=30, font_scale=0.62):
    banner = np.zeros((h, panel.shape[1], 3), dtype=np.uint8)
    cv2.putText(banner, text, (8, h - 9), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([banner, panel])


def _add_row_label(row_img, text, w=255):
    pad = np.zeros((row_img.shape[0], w, 3), dtype=np.uint8)
    y = row_img.shape[0] // 2 + 8
    cv2.putText(pad, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    return np.hstack([pad, row_img])


def _save_pair(path_no_ext, img, max_w=1800):
    png_p = f"{path_no_ext}.png"
    jpg_p = f"{path_no_ext}.jpg"
    cv2.imwrite(png_p, img)
    if img.shape[1] > max_w:
        nh = int(round(img.shape[0] * max_w / img.shape[1]))
        img_j = cv2.resize(img, (max_w, nh), interpolation=cv2.INTER_AREA)
    else:
        img_j = img
    cv2.imwrite(jpg_p, img_j, [cv2.IMWRITE_JPEG_QUALITY, 92])


class MechanismHook:
    def __init__(self, model):
        self.deg_grids = []
        self.dcgf_weights = None
        self.dghfi_gates = None
        self.handles = []

        self.handles.append(model.deg_enc.register_forward_hook(self._hook_deg))
        if hasattr(model, "fuse1") and hasattr(model.fuse1, "gate_conv"):
            self.handles.append(model.fuse1.gate_conv.register_forward_hook(self._hook_dcgf))
        if getattr(model, "dg_hfi", None) is not None and hasattr(model.dg_hfi, "gate_conv"):
            self.handles.append(model.dg_hfi.gate_conv.register_forward_hook(self._hook_dghfi))

    def _hook_deg(self, mod, inp, out):
        # deg_enc returns (grid_out, tok, vec, logits); forward calls IR first, VI second
        self.deg_grids.append(out[0].detach())

    def _hook_dcgf(self, mod, inp, out):
        self.dcgf_weights = F.softmax(out.detach(), dim=1)

    def _hook_dghfi(self, mod, inp, out):
        self.dghfi_gates = torch.sigmoid(out.detach())

    def clear(self):
        self.deg_grids.clear()
        self.dcgf_weights = None
        self.dghfi_gates = None

    def remove(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def forward_with_hooks(model, hook, lq_ir_rgb, lq_vi_rgb, device):
    ir_t = _to_tensor(lq_ir_rgb, device)
    vi_t = _to_tensor(lq_vi_rgb, device)
    _, _, h, w = ir_t.shape
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    ir_p = F.pad(ir_t, (0, pad_w, 0, pad_h), "reflect")
    vi_p = F.pad(vi_t, (0, pad_w, 0, pad_h), "reflect")

    hook.clear()
    out = model(ir_p, vi_p)
    assert len(hook.deg_grids) == 2, f"Expected 2 deg_enc calls, got {len(hook.deg_grids)}"
    dp_ir_grid, dp_vi_grid = hook.deg_grids[0], hook.deg_grids[1]

    res = {
        "fusion": out["fusion"][:, :, :h, :w].squeeze(0).permute(1, 2, 0).cpu().numpy(),
        "w_vis": out["w_vis"][:, :, :h, :w].squeeze(0).squeeze(0).cpu().numpy(),
        "F_D": out["detail_feat"][:, :, :h, :w].squeeze(0),  # (C, H, W) on GPU for fast norm
        "dp_ir_grid": dp_ir_grid.squeeze(0).cpu().numpy(),
        "dp_vi_grid": dp_vi_grid.squeeze(0).cpu().numpy(),
        "dcgf_w_ir": hook.dcgf_weights[:, 0, :h, :w].squeeze(0).cpu().numpy() if hook.dcgf_weights is not None else None,
        "dcgf_w_vi": hook.dcgf_weights[:, 1, :h, :w].squeeze(0).cpu().numpy() if hook.dcgf_weights is not None else None,
        "dghfi_g_ir": hook.dghfi_gates[:, 0, :h, :w].squeeze(0).cpu().numpy() if hook.dghfi_gates is not None else None,
        "dghfi_g_vi": hook.dghfi_gates[:, 1, :h, :w].squeeze(0).cpu().numpy() if hook.dghfi_gates is not None else None,
    }
    return res


def _build_mech_row(lq_ir, lq_vi, res, tile_w=240, tile_h=180):
    h, w = lq_vi.shape[:2]
    dp_vi_l2 = np.linalg.norm(res["dp_vi_grid"], axis=0)
    dp_ir_l2 = np.linalg.norm(res["dp_ir_grid"], axis=0)
    dp_vi_up = cv2.resize(dp_vi_l2, (w, h), interpolation=cv2.INTER_NEAREST)
    dp_ir_up = cv2.resize(dp_ir_l2, (w, h), interpolation=cv2.INTER_NEAREST)
    fd_l2 = torch.norm(res["F_D"], dim=0).cpu().numpy()

    g_diff = res["dghfi_g_vi"] - res["dghfi_g_ir"]  # in [-1, 1]
    g_diff_01 = np.clip((g_diff + 1.0) * 0.5, 0.0, 1.0)

    tiles = [
        _rgb_to_bgr_u8(lq_vi),
        _rgb_to_bgr_u8(lq_ir),
        _colorize(_norm_map(dp_vi_up, 0.0, 100.0), cv2.COLORMAP_INFERNO),
        _colorize(_norm_map(dp_ir_up, 0.0, 100.0), cv2.COLORMAP_INFERNO),
        _colorize(np.clip(res["dcgf_w_vi"], 0.0, 1.0), cv2.COLORMAP_TURBO),
        _colorize(g_diff_01, cv2.COLORMAP_TURBO),
        _colorize(np.clip(res["w_vis"], 0.0, 1.0), cv2.COLORMAP_TURBO),
        _colorize(_norm_map(fd_l2, 1.0, 99.0), cv2.COLORMAP_INFERNO),
        _rgb_to_bgr_u8(res["fusion"]),
    ]
    resized = [cv2.resize(t, (tile_w, tile_h), interpolation=cv2.INTER_AREA) for t in tiles]
    return np.hstack(resized)


def _gt_edge_flat_masks(gt_ir, gt_vi):
    y_ir = cv2.cvtColor(_rgb_to_bgr_u8(gt_ir), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    y_vi = cv2.cvtColor(_rgb_to_bgr_u8(gt_vi), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    g_ir = np.hypot(cv2.Sobel(y_ir, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(y_ir, cv2.CV_32F, 0, 1, ksize=3))
    g_vi = np.hypot(cv2.Sobel(y_vi, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(y_vi, cv2.CV_32F, 0, 1, ksize=3))
    g_max = np.maximum(g_ir, g_vi)
    edge_mask = g_max > float(np.percentile(g_max, 80.0))
    flat_mask = g_max < float(np.percentile(g_max, 30.0))
    return edge_mask, flat_mask


def _raw_hf_l2(lq_ir, lq_vi):
    ir_hf = lq_ir - cv2.blur(lq_ir, (3, 3))
    vi_hf = lq_vi - cv2.blur(lq_vi, (3, 3))
    return np.sqrt(np.sum(ir_hf ** 2 + vi_hf ** 2, axis=2))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed_deg", type=int, default=2026)
    ap.add_argument("--seed_ood", type=int, default=2027)
    args = ap.parse_args()

    device = torch.device("cuda")
    runs_dir = os.path.join(STAGE1_ROOT, "runs")
    results_dir = os.path.join(STAGE1_ROOT, "results")
    vis_dir = os.path.join(results_dir, "mechanism_vis")
    os.makedirs(vis_dir, exist_ok=True)

    full50k_ckpt = os.path.join(runs_dir, "full_50k_dspf_df_d32", "full_50k_dspf_df_d32_final.pth")
    model_50k = load_df_ckpt("dspf_df_v4", 32, full50k_ckpt, device)
    hook_50k = MechanismHook(model_50k)

    pairs = match_dataset_pairs(os.path.join(TEST_ROOT, "FMB"))
    assert len(pairs) == 280

    # Precompute deterministic FMB Clean, FMB-Deg (seed=2026), FMB-OOD (seed=2027)
    deg_helper = OnlineDegradationMSRS(patch_size=128, seed=args.seed_deg)
    rng_deg = np.random.RandomState(args.seed_deg)
    rng_ood = np.random.RandomState(args.seed_ood)

    clean_pairs = []
    deg_pairs = []
    ood_pairs = []
    pick_deg = {}
    pick_ood = {}
    for idx, (stem, ir_p, vi_p) in enumerate(pairs):
        ir_rgb = cv2.cvtColor(cv2.imread(ir_p, cv2.IMREAD_COLOR).astype(np.float32) / 255.0, cv2.COLOR_BGR2RGB)
        vi_rgb = cv2.cvtColor(cv2.imread(vi_p, cv2.IMREAD_COLOR).astype(np.float32) / 255.0, cv2.COLOR_BGR2RGB)
        sc = idx % 4
        d_ir, d_vi, d_lbl = make_degraded_pair(deg_helper, ir_rgb, vi_rgb, sc, rng_deg)
        o_ir, o_vi, o_lbl = make_ood_pair(ir_rgb, vi_rgb, sc, rng_ood)
        clean_pairs.append((stem, ir_rgb, vi_rgb, ir_rgb, vi_rgb, "Clean_280"))
        deg_pairs.append((stem, ir_rgb, vi_rgb, d_ir, d_vi, d_lbl))
        ood_pairs.append((stem, ir_rgb, vi_rgb, o_ir, o_vi, o_lbl))
        if sc not in pick_deg:
            pick_deg[sc] = idx
        if sc not in pick_ood:
            pick_ood[sc] = idx

    # 1. Visual Overview 1: Clean + S0..S3 (5 rows x 9 cols)
    col_headers = [
        "LQ_VI", "LQ_IR", "dp_vi_grid L2", "dp_ir_grid L2",
        "DCGF w_vi", "DG-HFI(g_vi-g_ir)", "w_vis", "F_D L2", "Fused"
    ]
    rows_5 = []
    # Clean row using index pick_deg[0]
    _, _, _, c_ir, c_vi, _ = clean_pairs[pick_deg[0]]
    res_c = forward_with_hooks(model_50k, hook_50k, c_ir, c_vi, device)
    rows_5.append(_add_row_label(_build_mech_row(c_ir, c_vi, res_c), "Clean"))
    for sc in range(4):
        idx = pick_deg[sc]
        _, _, _, lq_ir, lq_vi, lbl = deg_pairs[idx]
        res_d = forward_with_hooks(model_50k, hook_50k, lq_ir, lq_vi, device)
        rows_5.append(_add_row_label(_build_mech_row(lq_ir, lq_vi, res_d), lbl))

    header_strip = np.hstack(
        [np.zeros((30, 255, 3), dtype=np.uint8)]
        + [_add_header(np.zeros((0, 240, 3), dtype=np.uint8), h) for h in col_headers]
    )
    grid_5 = np.vstack([header_strip] + rows_5)
    _save_pair(os.path.join(vis_dir, "mech_overview_5scenarios"), grid_5)

    # 2. Visual Overview 2: FMB-OOD (4 rows x 9 cols)
    ood_short_labels = {
        "OOD0_MotionBlur_VI": "OOD0_MotionBlur",
        "OOD1_ExtremeDark_HighNoise": "OOD1_ExtremeDark",
        "OOD2_JPEG_DenseFog_LowIR": "OOD2_JPEG_DenseFog",
        "OOD3_MotionDark_PeriodicStripe": "OOD3_PeriodicStripe",
    }
    rows_ood = []
    for sc in range(4):
        idx = pick_ood[sc]
        _, _, _, lq_ir, lq_vi, lbl = ood_pairs[idx]
        res_o = forward_with_hooks(model_50k, hook_50k, lq_ir, lq_vi, device)
        short_lbl = ood_short_labels.get(lbl, lbl[:19])
        rows_ood.append(_add_row_label(_build_mech_row(lq_ir, lq_vi, res_o), short_lbl))
    grid_ood = np.vstack([header_strip] + rows_ood)
    _save_pair(os.path.join(vis_dir, "mech_ood_scenarios"), grid_ood)

    # 3. Visual Comparison 3: F_D Anti-Noise Decoupling on S1_Glare_Noise & S3_DarkBlur_Stripe
    a4a_ckpt = os.path.join(runs_dir, "abl_A4a_no_dghfi", "abl_A4a_no_dghfi_final.pth")
    a8_ckpt = os.path.join(runs_dir, "abl_A8_no_freq_decouple", "abl_A8_no_freq_decouple_final.pth")
    model_a4a = load_df_ckpt("dspf_df_v4", 32, a4a_ckpt, device)
    model_a8 = load_df_ckpt("dspf_df_v4", 32, a8_ckpt, device) if os.path.isfile(a8_ckpt) else None

    fd_headers = ["LQ_VI", "LQ_IR", "Input Raw HF L2", "F_D (full_50k)", "F_D (A4a no_dghfi)"]
    if model_a8 is not None:
        fd_headers.append("F_coupled (A8 no_FD)")
    fd_rows = []
    tw, th = 260, 195
    for sc in [1, 3]:
        idx = pick_deg[sc]
        _, _, _, lq_ir, lq_vi, lbl = deg_pairs[idx]
        ir_t = _to_tensor(lq_ir, device)
        vi_t = _to_tensor(lq_vi, device)
        _, _, h, w = ir_t.shape
        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        ir_p = F.pad(ir_t, (0, pw, 0, ph), "reflect")
        vi_p = F.pad(vi_t, (0, pw, 0, ph), "reflect")

        raw_hf_map = _raw_hf_l2(lq_ir, lq_vi)
        hook_50k.clear()
        fd_50k = torch.norm(model_50k(ir_p, vi_p)["detail_feat"][:, :, :h, :w].squeeze(0), dim=0).cpu().numpy()
        hook_50k.clear()
        fd_a4a = torch.norm(model_a4a(ir_p, vi_p)["detail_feat"][:, :, :h, :w].squeeze(0), dim=0).cpu().numpy()
        tiles = [
            _rgb_to_bgr_u8(lq_vi),
            _rgb_to_bgr_u8(lq_ir),
            _colorize(_norm_map(raw_hf_map, 1.0, 99.0), cv2.COLORMAP_INFERNO),
            _colorize(_norm_map(fd_50k, 1.0, 99.0), cv2.COLORMAP_INFERNO),
            _colorize(_norm_map(fd_a4a, 1.0, 99.0), cv2.COLORMAP_INFERNO),
        ]
        if model_a8 is not None:
            fd_a8 = torch.norm(model_a8(ir_p, vi_p)["detail_feat"][:, :, :h, :w].squeeze(0), dim=0).cpu().numpy()
            tiles.append(_colorize(_norm_map(fd_a8, 1.0, 99.0), cv2.COLORMAP_INFERNO))
        del ir_t, vi_t, ir_p, vi_p
        torch.cuda.empty_cache()
        row = np.hstack([cv2.resize(t, (tw, th), interpolation=cv2.INTER_AREA) for t in tiles])
        fd_rows.append(_add_row_label(row, lbl, w=255))
    fd_hdr_strip = np.hstack(
        [np.zeros((30, 255, 3), dtype=np.uint8)]
        + [_add_header(np.zeros((0, tw, 3), dtype=np.uint8), h) for h in fd_headers]
    )
    grid_fd = np.vstack([fd_hdr_strip] + fd_rows)
    _save_pair(os.path.join(vis_dir, "mech_fd_antinoise_compare"), grid_fd)
    del model_a4a, model_a8
    torch.cuda.empty_cache()

    # 4. Quantitative Mechanism Diagnostics over Clean (280), FMB-Deg (280), FMB-OOD (280)
    diag_rows = []
    suites = [
        ("FMB_Clean", clean_pairs, ["Clean_280"]),
        ("FMB_Deg", deg_pairs, SCENARIOS_DEG),
        ("FMB_OOD", ood_pairs, SCENARIOS_OOD),
    ]
    for suite_name, sample_list, sc_list in suites:
        records = []
        for stem, gt_ir, gt_vi, lq_ir, lq_vi, lbl in sample_list:
            res = forward_with_hooks(model_50k, hook_50k, lq_ir, lq_vi, device)
            edge_m, flat_m = _gt_edge_flat_masks(gt_ir, gt_vi)
            raw_hf = _raw_hf_l2(lq_ir, lq_vi)
            fd_l2 = torch.norm(res["F_D"], dim=0).cpu().numpy()
            raw_ratio = float(np.mean(raw_hf[edge_m]) / (np.mean(raw_hf[flat_m]) + 1e-8))
            fd_ratio = float(np.mean(fd_l2[edge_m]) / (np.mean(fd_l2[flat_m]) + 1e-8))
            records.append({
                "Scenario": lbl,
                "mean_w_vis": float(np.mean(res["w_vis"])),
                "mean_dcgf_w_vi": float(np.mean(res["dcgf_w_vi"])),
                "mean_dghfi_g_vi": float(np.mean(res["dghfi_g_vi"])),
                "mean_dghfi_g_ir": float(np.mean(res["dghfi_g_ir"])),
                "dp_vi_norm": float(np.linalg.norm(res["dp_vi_grid"], axis=0).mean()),
                "dp_ir_norm": float(np.linalg.norm(res["dp_ir_grid"], axis=0).mean()),
                "raw_hf_edge_flat_ratio": raw_ratio,
                "F_D_edge_flat_ratio": fd_ratio,
            })
        df_s = pd.DataFrame(records)
        iter_groups = list(sc_list) + (["ALL_280"] if len(sc_list) > 1 else [])
        for sc in iter_groups:
            sub = df_s if sc == "ALL_280" else df_s[df_s["Scenario"] == sc]
            row = {"Suite": suite_name, "Scenario": sc, "N": int(len(sub))}
            for c in [
                "mean_w_vis", "mean_dcgf_w_vi", "mean_dghfi_g_vi", "mean_dghfi_g_ir",
                "dp_vi_norm", "dp_ir_norm", "raw_hf_edge_flat_ratio", "F_D_edge_flat_ratio",
            ]:
                row[c] = float(sub[c].mean())
            diag_rows.append(row)
            print(
                f"[diag] {suite_name:9s} | {sc:30s} | w_vis={row['mean_w_vis']:.3f} "
                f"dcgf_vi={row['mean_dcgf_w_vi']:.3f} g_vi={row['mean_dghfi_g_vi']:.3f} g_ir={row['mean_dghfi_g_ir']:.3f} "
                f"| HF_E/F: {row['raw_hf_edge_flat_ratio']:.2f} -> F_D: {row['F_D_edge_flat_ratio']:.2f}",
                flush=True,
            )

    hook_50k.remove()
    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(os.path.join(results_dir, "p1_mechanism_diagnostics.csv"), index=False)
    print(f"[vis_mechanisms] Saved mechanism heatmaps and p1_mechanism_diagnostics.csv", flush=True)


if __name__ == "__main__":
    main()
