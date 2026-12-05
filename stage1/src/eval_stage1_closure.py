import argparse
import os
import sys
import time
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
from eval_degraded_stress import load_df_ckpt, load_official_dspf, make_degraded_pair
from eval_p1_scenarios_ood import SCENARIOS_DEG, SCENARIOS_OOD, make_ood_pair
from eval_unified import TARGET_DATASETS, TEST_ROOT, match_dataset_pairs


def _pad8(t):
    _, _, h, w = t.shape
    ph = (8 - h % 8) % 8
    pw = (8 - w % 8) % 8
    if ph == 0 and pw == 0:
        return t, h, w
    return F.pad(t, (0, pw, 0, ph), "reflect"), h, w


def _to_tensor(rgb_np, device):
    return torch.from_numpy(rgb_np.transpose(2, 0, 1)).unsqueeze(0).to(device)


@torch.no_grad()
def _forward_raw(m_arch, m_obj, ir_t, vi_t):
    ir_p, h, w = _pad8(ir_t)
    vi_p, _, _ = _pad8(vi_t)
    if m_arch == "dspf_official":
        sp_lq = m_obj["net_sp"](torch.cat([ir_p, vi_p], dim=1))
        dp_ir, _ = m_obj["net_dp"](ir_p)
        dp_vi, _ = m_obj["net_dp"](vi_p)
        cond = torch.cat([sp_lq, dp_ir, dp_vi], dim=-1)
        sp = m_obj["diffusion"](ir_t, vi_t, cond)
        out = m_obj["net_g"](ir_p, vi_p, dp_ir, dp_vi, sp)["fusion"]
    else:
        out = m_obj(ir_p, vi_p)["fusion"]
    return out[:, :, :h, :w]


@torch.no_grad()
def run_efficiency_aligned(device, results_dir, runs_dir):
    # Strictly identical runtime configuration for all compared methods
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    models = [
        ("DSPFusion_v1.0_official", "dspf_official", lambda: load_official_dspf(os.path.join(STAGE1_ROOT, "DSPFusion/ckpt"), device)),
        ("full_50k_dspf_df_d32", "dspf_df_v4", lambda: load_df_ckpt("dspf_df_v4", 32, os.path.join(runs_dir, "full_50k_dspf_df_d32/full_50k_dspf_df_d32_final.pth"), device)),
        ("full_50k_no_sfdpm", "dspf_df_v4", lambda: load_df_ckpt("dspf_df_v4", 32, os.path.join(runs_dir, "full_50k_no_sfdpm/full_50k_no_sfdpm_final.pth"), device)),
    ]

    rows = []
    # Part A: Fixed resolutions (H, W) -> standard WxH landscape formatting
    res_list = [(128, 128), (480, 640), (600, 800), (1024, 1280)]
    for m_name, m_arch, loader_fn in models:
        m_obj = loader_fn()
        for (H, W) in res_list:
            ir_t = torch.rand(1, 3, H, W, device=device)
            vi_t = torch.rand(1, 3, H, W, device=device)
            try:
                for _ in range(15):
                    _ = _forward_raw(m_arch, m_obj, ir_t, vi_t)
                torch.cuda.synchronize()
                ts = []
                for _ in range(40):
                    t0 = time.perf_counter()
                    _ = _forward_raw(m_arch, m_obj, ir_t, vi_t)
                    torch.cuda.synchronize()
                    ts.append((time.perf_counter() - t0) * 1000.0)
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                _ = _forward_raw(m_arch, m_obj, ir_t, vi_t)
                torch.cuda.synchronize()
                peak_mb = torch.cuda.max_memory_allocated() / 1024.0 / 1024.0
                mean_ms = float(sum(ts) / len(ts))
                fps = float(1000.0 / mean_ms)
                rows.append({
                    "Benchmark": "FixedRes",
                    "Scope": f"{W}x{H}",
                    "Method": m_name,
                    "N": 40,
                    "MeanLatency_ms": mean_ms,
                    "FPS": fps,
                    "PeakVRAM_MB": peak_mb,
                    "Status": "OK",
                })
                print(f"[eff FixedRes] {m_name:24s} | {W:4d}x{H:<4d} | {mean_ms:7.2f} ms | {fps:6.2f} FPS | VRAM={peak_mb:7.1f} MB", flush=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                rows.append({
                    "Benchmark": "FixedRes",
                    "Scope": f"{W}x{H}",
                    "Method": m_name,
                    "N": 0,
                    "MeanLatency_ms": np.nan,
                    "FPS": np.nan,
                    "PeakVRAM_MB": np.nan,
                    "Status": "OOM",
                })
                print(f"[eff FixedRes] {m_name:24s} | {W:4d}x{H:<4d} | OOM", flush=True)
            del ir_t, vi_t
            torch.cuda.empty_cache()
        del m_obj
        torch.cuda.empty_cache()

    # Part B: Real Clean 655 dataset timing under identical benchmark=False, tf32=False
    clean_pairs = {}
    for ds_name in TARGET_DATASETS:
        ds_items = []
        for stem, ir_p, vi_p in match_dataset_pairs(os.path.join(TEST_ROOT, ds_name)):
            ir_rgb = cv2.cvtColor(cv2.imread(ir_p, cv2.IMREAD_COLOR).astype(np.float32) / 255.0, cv2.COLOR_BGR2RGB)
            vi_rgb = cv2.cvtColor(cv2.imread(vi_p, cv2.IMREAD_COLOR).astype(np.float32) / 255.0, cv2.COLOR_BGR2RGB)
            ds_items.append((stem, ir_rgb, vi_rgb))
        clean_pairs[ds_name] = ds_items

    for m_name, m_arch, loader_fn in models[:2]:
        m_obj = loader_fn()
        # 10 warmup forwards before TNO to exclude CUDA init
        w_ir = torch.rand(1, 3, 256, 256, device=device)
        w_vi = torch.rand(1, 3, 256, 256, device=device)
        for _ in range(10):
            _ = _forward_raw(m_arch, m_obj, w_ir, w_vi)
        torch.cuda.synchronize()
        del w_ir, w_vi

        all_times = []
        for ds_name in TARGET_DATASETS:
            ds_ts = []
            for _, ir_rgb, vi_rgb in clean_pairs[ds_name]:
                ir_t = _to_tensor(ir_rgb, device)
                vi_t = _to_tensor(vi_rgb, device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = _forward_raw(m_arch, m_obj, ir_t, vi_t)
                torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                ds_ts.append(dt_ms)
                all_times.append(dt_ms)
            mean_ms = float(np.mean(ds_ts))
            rows.append({
                "Benchmark": "Clean655_Real",
                "Scope": ds_name,
                "Method": m_name,
                "N": len(ds_ts),
                "MeanLatency_ms": mean_ms,
                "FPS": float(1000.0 / mean_ms),
                "PeakVRAM_MB": np.nan,
                "Status": "OK",
            })
            print(f"[eff Clean655] {m_name:24s} | {ds_name:10s} (N={len(ds_ts):3d}) | {mean_ms:7.2f} ms", flush=True)
        mean_all = float(np.mean(all_times))
        rows.append({
            "Benchmark": "Clean655_Real",
            "Scope": "ALL_655",
            "Method": m_name,
            "N": len(all_times),
            "MeanLatency_ms": mean_all,
            "FPS": float(1000.0 / mean_all),
            "PeakVRAM_MB": np.nan,
            "Status": "OK",
        })
        print(f"[eff Clean655] {m_name:24s} | ALL_655    (N=655) | {mean_all:7.2f} ms", flush=True)
        del m_obj
        torch.cuda.empty_cache()

    pd.DataFrame(rows).to_csv(os.path.join(results_dir, "p1_efficiency_aligned.csv"), index=False)


def _clf_metrics(cm):
    k = cm.shape[0]
    total = float(cm.sum())
    acc = float(np.trace(cm) / max(1.0, total))
    f1s = []
    per_cls = []
    for c in range(k):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        rec = tp / max(1.0, tp + fn)
        prec = tp / max(1.0, tp + fp)
        f1 = 2.0 * prec * rec / max(1e-12, prec + rec)
        f1s.append(f1)
        per_cls.append((int(cm[c, :].sum()), prec, rec, f1))
    return acc, float(np.mean(f1s)), per_cls


@torch.no_grad()
def run_prior_and_rectifier_eval(device, results_dir, runs_dir):
    ckpt_path = os.path.join(runs_dir, "full_50k_dspf_df_d32", "full_50k_dspf_df_d32_final.pth")
    model = load_df_ckpt("dspf_df_v4", 32, ckpt_path, device)
    pairs = match_dataset_pairs(os.path.join(TEST_ROOT, "FMB"))
    assert len(pairs) == 280

    # 1. Single-degradation classification accuracy + confusion matrix on FMB (seed=2028)
    deg_eval = OnlineDegradationMSRS(patch_size=128, seed=2028)
    rng_vi = np.random.RandomState(2028)
    rng_ir = np.random.RandomState(3028)
    vi_names = ["Norm", "LowLight", "Glare", "HazeRain", "BlurNoise"]
    ir_names = ["Norm", "ThermalNoise", "Stripe", "LowContrast"]
    cm_vi = np.zeros((5, 5), dtype=np.int64)
    cm_ir_4x4 = np.zeros((4, 4), dtype=np.int64)
    cm_ir_4x5 = np.zeros((4, 5), dtype=np.int64)

    loaded_pairs = []
    for idx, (stem, ir_p, vi_p) in enumerate(pairs):
        ir_rgb = cv2.cvtColor(cv2.imread(ir_p, cv2.IMREAD_COLOR).astype(np.float32) / 255.0, cv2.COLOR_BGR2RGB)
        vi_rgb = cv2.cvtColor(cv2.imread(vi_p, cv2.IMREAD_COLOR).astype(np.float32) / 255.0, cv2.COLOR_BGR2RGB)
        loaded_pairs.append((stem, ir_rgb, vi_rgb))

        vi_gt_cls = idx % 5
        ir_gt_cls = idx % 4
        lq_vi, _ = deg_eval._degrade_vi(vi_rgb, is_night=(idx % 2 == 1), rng=rng_vi, forced_deg=vi_gt_cls)
        lq_ir, _ = deg_eval._degrade_ir(ir_rgb, rng=rng_ir, forced_deg=ir_gt_cls)

        vi_p_t, _, _ = _pad8(_to_tensor(lq_vi, device))
        ir_p_t, _, _ = _pad8(_to_tensor(lq_ir, device))
        _, _, _, logits_vi = model.deg_enc(vi_p_t)
        _, _, _, logits_ir = model.deg_enc(ir_p_t)
        cm_vi[vi_gt_cls, int(logits_vi.argmax(dim=-1).item())] += 1
        cm_ir_4x4[ir_gt_cls, int(logits_ir[:, :4].argmax(dim=-1).item())] += 1
        cm_ir_4x5[ir_gt_cls, int(logits_ir.argmax(dim=-1).item())] += 1

    vi_acc, vi_mf1, vi_cls = _clf_metrics(cm_vi)
    ir_c_acc, ir_c_mf1, ir_c_cls = _clf_metrics(cm_ir_4x4)
    ir_r_acc, ir_r_mf1, ir_r_cls = _clf_metrics(cm_ir_4x5)
    print(
        f"[deg_enc] VI_5Class Top1={vi_acc*100:.2f}%, Macro-F1={vi_mf1:.4f} | "
        f"IR_Constrained Top1={ir_c_acc*100:.2f}%, Macro-F1={ir_c_mf1:.4f} | "
        f"IR_Raw5 Top1={ir_r_acc*100:.2f}%, OutOfRange4={int(cm_ir_4x5[:, 4].sum())}/280",
        flush=True,
    )

    cm_rows = []
    for task_name, cls_names, cm, cls_stats, tot_acc, m_f1 in [
        ("VI_5Class", vi_names, cm_vi, vi_cls, vi_acc, vi_mf1),
        ("IR_4Class_Constrained", ir_names, cm_ir_4x4, ir_c_cls, ir_c_acc, ir_c_mf1),
        ("IR_4Class_Raw5", ir_names, cm_ir_4x5, ir_r_cls, ir_r_acc, ir_r_mf1),
    ]:
        for c, cname in enumerate(cls_names):
            supp, prec, rec, f1 = cls_stats[c]
            row = {
                "Task": task_name,
                "RowType": "PerClass",
                "TrueClass": f"{c}:{cname}",
                "Support": supp,
                "Top1_Acc_or_Recall": rec,
                "Precision": prec,
                "F1": f1,
            }
            for j in range(5):
                row[f"Pred_{j}"] = int(cm[c, j]) if j < cm.shape[1] else np.nan
            cm_rows.append(row)
        cm_rows.append({
            "Task": task_name,
            "RowType": "Summary",
            "TrueClass": "ALL",
            "Support": int(cm.sum()),
            "Top1_Acc_or_Recall": tot_acc,
            "Precision": tot_acc,
            "F1": m_f1,
            "Pred_0": np.nan, "Pred_1": np.nan, "Pred_2": np.nan, "Pred_3": np.nan, "Pred_4": np.nan,
        })
    pd.DataFrame(cm_rows).to_csv(os.path.join(results_dir, "p1_deg_confusion.csv"), index=False)

    # 2. One-step Semantic Rectifier fidelity on FMB-Clean, FMB-Deg (seed=2026), FMB-OOD (seed=2027)
    deg_helper = OnlineDegradationMSRS(patch_size=128, seed=2026)
    rng_deg = np.random.RandomState(2026)
    rng_ood = np.random.RandomState(2027)

    suite_data = {"FMB_Clean": [], "FMB_Deg": [], "FMB_OOD": []}
    for idx, (stem, ir_rgb, vi_rgb) in enumerate(loaded_pairs):
        sc = idx % 4
        d_ir, d_vi, d_lbl = make_degraded_pair(deg_helper, ir_rgb, vi_rgb, sc, rng_deg)
        o_ir, o_vi, o_lbl = make_ood_pair(ir_rgb, vi_rgb, sc, rng_ood)
        suite_data["FMB_Clean"].append((ir_rgb, vi_rgb, ir_rgb, vi_rgb, "Clean_280"))
        suite_data["FMB_Deg"].append((ir_rgb, vi_rgb, d_ir, d_vi, d_lbl))
        suite_data["FMB_OOD"].append((ir_rgb, vi_rgb, o_ir, o_vi, o_lbl))

    rect_rows = []
    for suite_name, items in suite_data.items():
        records = []
        for gt_ir, gt_vi, lq_ir, lq_vi, lbl in items:
            gt_ir_p, _, _ = _pad8(_to_tensor(gt_ir, device))
            gt_vi_p, _, _ = _pad8(_to_tensor(gt_vi, device))
            lq_ir_p, _, _ = _pad8(_to_tensor(lq_ir, device))
            lq_vi_p, _, _ = _pad8(_to_tensor(lq_vi, device))

            sp_gt = model.sem_enc(gt_ir_p, gt_vi_p)
            sp_lq = model.sem_enc(lq_ir_p, lq_vi_p)
            _, dp_ir_tok, _, _ = model.deg_enc(lq_ir_p)
            _, dp_vi_tok, _, _ = model.deg_enc(lq_vi_p)
            sp_hat = model.rectifier(sp_lq, dp_ir_tok, dp_vi_tok)

            cos_b = float(F.cosine_similarity(sp_lq, sp_gt, dim=-1).mean().item())
            cos_a = float(F.cosine_similarity(sp_hat, sp_gt, dim=-1).mean().item())
            l1_b = float(F.l1_loss(sp_lq, sp_gt).item())
            l1_a = float(F.l1_loss(sp_hat, sp_gt).item())
            mse_b = float(F.mse_loss(sp_lq, sp_gt).item())
            mse_a = float(F.mse_loss(sp_hat, sp_gt).item())
            records.append({
                "Scenario": lbl,
                "cos_before": cos_b,
                "cos_after": cos_a,
                "delta_cos": cos_a - cos_b,
                "l1_before": l1_b,
                "l1_after": l1_a,
                "l1_drop_pct": (l1_b - l1_a) / (l1_b + 1e-8) * 100.0,
                "mse_before": mse_b,
                "mse_after": mse_a,
            })
        df_s = pd.DataFrame(records)
        sc_groups = ["Clean_280"] if suite_name == "FMB_Clean" else (
            (SCENARIOS_DEG if suite_name == "FMB_Deg" else SCENARIOS_OOD) + ["ALL_280"]
        )
        for sc in sc_groups:
            sub = df_s if sc == "ALL_280" else df_s[df_s["Scenario"] == sc]
            row = {"Suite": suite_name, "Scenario": sc, "N": int(len(sub))}
            for col in ["cos_before", "cos_after", "delta_cos", "l1_before", "l1_after", "l1_drop_pct", "mse_before", "mse_after"]:
                row[col] = float(sub[col].mean())
            rect_rows.append(row)
            print(
                f"[rect] {suite_name:9s} | {sc:30s} | cos: {row['cos_before']:.4f}->{row['cos_after']:.4f} "
                f"({row['delta_cos']:+.4f}) | L1: {row['l1_before']:.4f}->{row['l1_after']:.4f} ({row['l1_drop_pct']:+.1f}%)",
                flush=True,
            )

    pd.DataFrame(rect_rows).to_csv(os.path.join(results_dir, "p1_prior_rectifier_eval.csv"), index=False)
    del model
    torch.cuda.empty_cache()


def _pick_roi(ir_bgr, vi_bgr, roi_frac=0.22):
    h, w = ir_bgr.shape[:2]
    g_ir = cv2.cvtColor(ir_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_vi = cv2.cvtColor(vi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    s_ir = np.abs(cv2.Sobel(g_ir, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(g_ir, cv2.CV_32F, 0, 1, ksize=3))
    s_vi = np.abs(cv2.Sobel(g_vi, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(g_vi, cv2.CV_32F, 0, 1, ksize=3))
    energy = 0.5 * (s_ir + s_vi)

    rw = max(48, int(round(w * roi_frac)))
    rh = max(48, int(round(h * roi_frac)))
    inset_w = int(round(w * 0.40))
    inset_h = int(round(h * 0.40))
    integ = cv2.integral(energy)

    best_score = -1.0
    best_xy = (w // 4, h // 4)
    step_y = max(4, h // 40)
    step_x = max(4, w // 40)
    for y in range(max(8, h // 10), max(9, h - rh - 8), step_y):
        for x in range(max(8, w // 10), max(9, w - rw - 8), step_x):
            # Avoid overlapping the bottom-right zoom inset corner
            if (x + rw > w - inset_w - 10) and (y + rh > h - inset_h - 10):
                continue
            score = float(integ[y + rh, x + rw] - integ[y, x + rw] - integ[y + rh, x] + integ[y, x])
            if score > best_score:
                best_score = score
                best_xy = (x, y)
    return best_xy[0], best_xy[1], rw, rh


def _annotate_zoom(img_bgr, roi_box):
    x, y, rw, rh = roi_box
    h, w = img_bgr.shape[:2]
    crop = img_bgr[y:y + rh, x:x + rw].copy()
    inset_w = int(round(w * 0.38))
    inset_h = int(round(inset_w * rh / max(1, rw)))
    if inset_h > int(h * 0.44):
        inset_h = int(h * 0.44)
        inset_w = int(round(inset_h * rw / max(1, rh)))
    zoom = cv2.resize(crop, (inset_w, inset_h), interpolation=cv2.INTER_CUBIC)
    out = img_bgr.copy()
    cv2.rectangle(out, (x, y), (x + rw, y + rh), (0, 0, 255), 2)
    y2, x2 = h - 4, w - 4
    y1, x1 = y2 - inset_h, x2 - inset_w
    out[y1:y2, x1:x2] = zoom
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 2)
    return out


def _compose_strip(panel_list, headers, target_h=300, max_jpg_w=1800, out_base=""):
    resized = []
    for p, hdr in zip(panel_list, headers):
        ph, pw = p.shape[:2]
        tw = max(120, int(round(pw * target_h / ph)))
        rp = cv2.resize(p, (tw, target_h), interpolation=cv2.INTER_AREA)
        banner = np.zeros((32, tw, 3), dtype=np.uint8)
        cv2.putText(banner, hdr, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        resized.append(np.vstack([banner, rp]))
    strip = np.concatenate(resized, axis=1)
    cv2.imwrite(f"{out_base}.png", strip)
    if strip.shape[1] > max_jpg_w:
        nh = int(round(strip.shape[0] * max_jpg_w / strip.shape[1]))
        jpg = cv2.resize(strip, (max_jpg_w, nh), interpolation=cv2.INTER_AREA)
    else:
        jpg = strip
    cv2.imwrite(f"{out_base}.jpg", jpg, [cv2.IMWRITE_JPEG_QUALITY, 92])


def _find_img(folder, stem):
    for ext in (".png", ".jpg", ".jpeg", ".bmp"):
        p = os.path.join(folder, f"{stem}{ext}")
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Missing fused image for {stem} in {folder}")


def run_qualitative_strips(results_dir, runs_dir):
    # 1. Clean 4-dataset zoom-in visual strips
    clean_vis_dir = os.path.join(results_dir, "visuals_clean_zoom")
    os.makedirs(clean_vis_dir, exist_ok=True)
    for ds_name in TARGET_DATASETS:
        pairs = match_dataset_pairs(os.path.join(TEST_ROOT, ds_name))
        # Pick representative high-detail pair deterministically across dataset
        scored = []
        for idx, (stem, ir_p, vi_p) in enumerate(pairs[:min(len(pairs), 80)]):
            g_ir = cv2.imread(ir_p, cv2.IMREAD_GRAYSCALE).astype(np.float32)
            g_vi = cv2.imread(vi_p, cv2.IMREAD_GRAYSCALE).astype(np.float32)
            e = float(np.mean(np.abs(cv2.Sobel(g_vi, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(g_ir, cv2.CV_32F, 1, 0, ksize=3))))
            scored.append((e, stem, ir_p, vi_p))
        scored.sort(key=lambda x: x[0])
        _, stem, ir_p, vi_p = scored[int(0.75 * len(scored))]

        ir_bgr = cv2.imread(ir_p, cv2.IMREAD_COLOR)
        vi_bgr = cv2.imread(vi_p, cv2.IMREAD_COLOR)
        off_bgr = cv2.imread(_find_img(os.path.join(STAGE1_ROOT, "outputs/DSPFusion_v1.0_official", ds_name), stem), cv2.IMREAD_COLOR)
        df_bgr = cv2.imread(_find_img(os.path.join(runs_dir, "full_50k_dspf_df_d32/eval_outputs", ds_name), stem), cv2.IMREAD_COLOR)
        nosf_bgr = cv2.imread(_find_img(os.path.join(runs_dir, "full_50k_no_sfdpm/eval_outputs", ds_name), stem), cv2.IMREAD_COLOR)

        roi = _pick_roi(ir_bgr, vi_bgr)
        panels = [_annotate_zoom(im, roi) for im in [vi_bgr, ir_bgr, off_bgr, df_bgr, nosf_bgr]]
        headers = ["Clean_VI", "Clean_IR", "DSPF_Official", "DSPF-DF_50k", "50k_no_SFDPM"]
        out_base = os.path.join(clean_vis_dir, f"clean_zoom_{ds_name}_{stem}")
        _compose_strip(panels, headers, target_h=300, max_jpg_w=1800, out_base=out_base)
        print(f"[vis clean_zoom] Saved {out_base}.jpg (ROI={roi})", flush=True)

    # 2. Core ablation FMB-Degraded visual strips (S0, S1, S3)
    abl_vis_dir = os.path.join(results_dir, "visuals_ablation")
    os.makedirs(abl_vis_dir, exist_ok=True)
    deg_helper = OnlineDegradationMSRS(patch_size=128, seed=2026)
    rng_deg = np.random.RandomState(2026)
    fmb_pairs = match_dataset_pairs(os.path.join(TEST_ROOT, "FMB"))
    picks = {}
    for idx, (stem, ir_p, vi_p) in enumerate(fmb_pairs):
        ir_rgb = cv2.cvtColor(cv2.imread(ir_p, cv2.IMREAD_COLOR).astype(np.float32) / 255.0, cv2.COLOR_BGR2RGB)
        vi_rgb = cv2.cvtColor(cv2.imread(vi_p, cv2.IMREAD_COLOR).astype(np.float32) / 255.0, cv2.COLOR_BGR2RGB)
        sc = idx % 4
        lq_ir, lq_vi, lbl = make_degraded_pair(deg_helper, ir_rgb, vi_rgb, sc, rng_deg)
        if sc in (0, 1, 3) and sc not in picks:
            picks[sc] = (stem, ir_p, vi_p, lq_ir, lq_vi, lbl)

    abl_dirs = [
        ("Full_50k", os.path.join(runs_dir, "degraded_stress_full50k/full_50k_dspf_df_d32/FMB")),
        ("A1_no_deg", os.path.join(runs_dir, "degraded_stress_abl_A1_no_deg/abl_A1_no_deg/FMB")),
        ("A4b_no_Ret", os.path.join(runs_dir, "degraded_stress_abl_A4b_no_retinex/abl_A4b_no_retinex/FMB")),
        ("A8_no_FD", os.path.join(runs_dir, "degraded_stress_abl_A8_no_freq_decouple/abl_A8_no_freq_decouple/FMB")),
        ("50k_no_SFDPM", os.path.join(runs_dir, "degraded_stress_full_50k_no_sfdpm/full_50k_no_sfdpm/FMB")),
    ]
    for sc in (0, 1, 3):
        stem, ir_p, vi_p, lq_ir, lq_vi, lbl = picks[sc]
        clean_ir = cv2.imread(ir_p, cv2.IMREAD_COLOR)
        clean_vi = cv2.imread(vi_p, cv2.IMREAD_COLOR)
        roi = _pick_roi(clean_ir, clean_vi)

        vi_deg_bgr = cv2.cvtColor((lq_vi * 255.0).clip(0, 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
        ir_deg_bgr = cv2.cvtColor((lq_ir * 255.0).clip(0, 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
        imgs = [vi_deg_bgr, ir_deg_bgr] + [cv2.imread(_find_img(d, stem), cv2.IMREAD_COLOR) for _, d in abl_dirs]
        panels = [_annotate_zoom(im, roi) for im in imgs]
        headers = ["Deg_VI", "Deg_IR"] + [n for n, _ in abl_dirs]
        out_base = os.path.join(abl_vis_dir, f"ablation_{lbl}_{stem}")
        _compose_strip(panels, headers, target_h=270, max_jpg_w=1800, out_base=out_base)
        print(f"[vis ablation] Saved {out_base}.jpg (ROI={roi})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["efficiency", "prior", "visuals", "all"], default="all")
    args = ap.parse_args()

    device = torch.device("cuda")
    results_dir = os.path.join(STAGE1_ROOT, "results")
    runs_dir = os.path.join(STAGE1_ROOT, "runs")
    os.makedirs(results_dir, exist_ok=True)

    if args.mode in ("efficiency", "all"):
        run_efficiency_aligned(device, results_dir, runs_dir)
    if args.mode in ("prior", "all"):
        run_prior_and_rectifier_eval(device, results_dir, runs_dir)
    if args.mode in ("visuals", "all"):
        run_qualitative_strips(results_dir, runs_dir)
    print("=== STAGE1_CLOSURE ALL DONE ===", flush=True)


if __name__ == "__main__":
    main()
