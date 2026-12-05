import argparse
import glob
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
STAGE1_ROOT = os.path.dirname(CUR_DIR)
DSPF_ROOT = os.path.join(STAGE1_ROOT, "DSPFusion")
sys.path.insert(0, CUR_DIR)
sys.path.insert(0, STAGE1_ROOT)
sys.path.insert(0, DSPF_ROOT)

from eval_unified import (
    TEST_ROOT,
    TARGET_DATASETS,
    compute_niqe_proxy,
    eval_single_pair,
    match_dataset_pairs,
)
from eval_degraded_stress import infer_single, load_baseline_ckpt, load_df_ckpt, load_official_dspf

METRICS = ["EN", "SD", "SF", "MI", "SCD", "VIF", "Qabf", "SSIM", "AG", "NABF"]
SCENARIOS_DEG = ["S0_LowLight_VI", "S1_Glare_Noise", "S2_HazeRain_VI", "S3_DarkBlur_Stripe"]
SCENARIOS_OOD = [
    "OOD0_MotionBlur_VI",
    "OOD1_ExtremeDark_HighNoise",
    "OOD2_JPEG_DenseFog_LowIR",
    "OOD3_MotionDark_PeriodicStripe",
]
LLVIP_ROOT = "/home/hyhz/HT/test_img/LLVIP_test"
DET_ROOT = os.path.join(STAGE1_ROOT, "detection_eval")


def _index_images(folder):
    if not os.path.isdir(folder):
        return {}
    return {
        os.path.splitext(f)[0]: os.path.join(folder, f)
        for f in sorted(os.listdir(folder))
        if os.path.splitext(f)[1].lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif")
    }


def _eval_tasks(tasks, workers=8):
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(eval_single_pair, tasks))
    return [eval_single_pair(t) for t in tasks]


def discover_fmb_deg_dirs(runs_dir):
    """Auto-discover existing 280-image FMB-Degraded prediction folders under runs/."""
    found = {}
    candidates = [
        ("DSPFusion_v1.0_official", os.path.join(runs_dir, "degraded_stress_full50k", "DSPFusion_v1.0_official", "FMB")),
        ("fast_baseline_aligned", os.path.join(runs_dir, "degraded_stress_full50k", "fast_baseline_aligned", "FMB")),
        ("full_50k_dspf_df_d32", os.path.join(runs_dir, "degraded_stress_full50k", "full_50k_dspf_df_d32", "FMB")),
        ("full_50k_no_sfdpm", os.path.join(runs_dir, "degraded_stress_full_50k_no_sfdpm", "full_50k_no_sfdpm", "FMB")),
    ]
    for name, path in candidates:
        if len(_index_images(path)) == 280:
            found[name] = path

    # Full 15k reference in degraded_stress_v4s
    v4s_dir = os.path.join(runs_dir, "degraded_stress_v4s")
    if os.path.isdir(v4s_dir):
        for sub in sorted(os.listdir(v4s_dir)):
            fmb_dir = os.path.join(v4s_dir, sub, "FMB")
            if os.path.isdir(fmb_dir) and len(_index_images(fmb_dir)) == 280:
                if "med_v4s" in sub:
                    found["abl_full_15k"] = fmb_dir

    # Single-variable ablations under degraded_stress_abl_*
    for stress_dir in sorted(glob.glob(os.path.join(runs_dir, "degraded_stress_abl_*"))):
        base_tag = os.path.basename(stress_dir).replace("degraded_stress_", "", 1)
        for sub in sorted(os.listdir(stress_dir)):
            fmb_dir = os.path.join(stress_dir, sub, "FMB")
            if os.path.isdir(fmb_dir) and len(_index_images(fmb_dir)) == 280:
                m_name = sub if sub.startswith("abl_") else base_tag
                found[m_name] = fmb_dir
    return found


def run_split_fmb_deg(workers=8):
    runs_dir = os.path.join(STAGE1_ROOT, "runs")
    results_dir = os.path.join(STAGE1_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)

    pairs = match_dataset_pairs(os.path.join(TEST_ROOT, "FMB"))
    assert len(pairs) == 280, f"Expected 280 FMB pairs, got {len(pairs)}"

    method_dirs = discover_fmb_deg_dirs(runs_dir)
    print(f"[split_fmb_deg] Discovered {len(method_dirs)} methods: {list(method_dirs.keys())}", flush=True)

    per_img_rows = []
    summary_rows = []
    for m_name, fmb_dir in method_dirs.items():
        fmap = _index_images(fmb_dir)
        tasks = []
        meta = []
        for idx, (stem, ir_p, vi_p) in enumerate(pairs):
            if stem not in fmap:
                raise FileNotFoundError(f"Missing {stem} in {fmb_dir}")
            tasks.append((stem, ir_p, vi_p, fmap[stem]))
            meta.append((stem, SCENARIOS_DEG[idx % 4]))
        res_list = _eval_tasks(tasks, workers=workers)
        m_df = pd.DataFrame(res_list)
        m_df.insert(0, "Scenario", [x[1] for x in meta])
        m_df.insert(0, "Stem", [x[0] for x in meta])
        m_df.insert(0, "Method", m_name)
        per_img_rows.append(m_df)

        for sc in SCENARIOS_DEG:
            sub = m_df[m_df["Scenario"] == sc]
            row = {"Method": m_name, "Scenario": sc, "N": int(len(sub))}
            for met in METRICS:
                row[met] = float(sub[met].mean())
            summary_rows.append(row)
        row_all = {"Method": m_name, "Scenario": "ALL_280", "N": int(len(m_df))}
        for met in METRICS:
            row_all[met] = float(m_df[met].mean())
        summary_rows.append(row_all)
        print(
            f"[split_fmb_deg] {m_name:24s} | ALL_280 Qabf={row_all['Qabf']:.4f} "
            f"| S0={summary_rows[-5]['Qabf']:.4f} S1={summary_rows[-4]['Qabf']:.4f} "
            f"S2={summary_rows[-3]['Qabf']:.4f} S3={summary_rows[-2]['Qabf']:.4f}",
            flush=True,
        )

    per_img_df = pd.concat(per_img_rows, ignore_index=True)
    sum_df = pd.DataFrame(summary_rows)
    per_img_df.to_csv(os.path.join(results_dir, "p1_fmb_deg_per_image.csv"), index=False)
    sum_df.to_csv(os.path.join(results_dir, "p1_fmb_deg_by_scenario.csv"), index=False)
    print(f"[split_fmb_deg] Saved p1_fmb_deg_by_scenario.csv ({len(sum_df)} rows)", flush=True)


def _motion_blur(img, length, angle_deg):
    k = np.zeros((length, length), dtype=np.float32)
    k[length // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((length / 2.0 - 0.5, length / 2.0 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, M, (length, length))
    s = k.sum()
    if s > 1e-6:
        k = k / s
    else:
        k[length // 2, length // 2] = 1.0
    return cv2.filter2D(img, -1, k)


def make_ood_pair(ir_rgb, vi_rgb, scenario_id, rng):
    """Apply unseen OOD degradations (zero overlap with training distributions) in-memory."""
    if scenario_id == 0:
        # OOD0: Motion blur + read noise on VI; clean IR
        length = int(rng.choice([13, 19, 25]))
        angle = float(rng.uniform(-180.0, 180.0))
        lq_vi = _motion_blur(vi_rgb, length, angle)
        lq_vi = np.clip(lq_vi + rng.normal(0.0, float(rng.uniform(0.015, 0.03)), lq_vi.shape).astype(np.float32), 0.0, 1.0)
        lq_ir = ir_rgb.copy()
        label = SCENARIOS_OOD[0]
    elif scenario_id == 1:
        # OOD1: Extreme dark & heavy noise VI + heavy thermal/salt-pepper noise IR
        gamma = float(rng.uniform(3.5, 4.8))
        gain = float(rng.uniform(0.12, 0.24))
        n_vi = float(rng.uniform(0.035, 0.06))
        lq_vi = gain * np.power(np.clip(vi_rgb, 1e-4, 1.0), gamma)
        lq_vi = np.clip(lq_vi + rng.normal(0.0, n_vi, lq_vi.shape).astype(np.float32), 0.0, 1.0)

        std_ir = float(rng.uniform(0.07, 0.11))
        lq_ir = ir_rgb + rng.normal(0.0, std_ir, ir_rgb.shape).astype(np.float32)
        sp = rng.rand(*ir_rgb.shape[:2])
        lq_ir[sp < 0.001] = 1.0
        lq_ir[sp > 0.999] = 0.0
        lq_ir = np.clip(lq_ir, 0.0, 1.0)
        label = SCENARIOS_OOD[1]
    elif scenario_id == 2:
        # OOD2: Heavy JPEG compression + dense haze on VI + severe low-contrast IR
        q = int(rng.randint(10, 23))
        vi_u8 = (vi_rgb * 255.0).clip(0, 255).round().astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(vi_u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            dec = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        else:
            dec = vi_rgb.copy()
        h, w, _ = dec.shape
        low_res = rng.uniform(0.18, 0.35, (8, 8)).astype(np.float32)
        t_map = np.clip(cv2.resize(low_res, (w, h), interpolation=cv2.INTER_CUBIC), 0.18, 0.35)[..., None]
        A = float(rng.uniform(0.75, 0.95))
        lq_vi = np.clip(dec * t_map + A * (1.0 - t_map), 0.0, 1.0).astype(np.float32)

        alpha = float(rng.uniform(0.22, 0.38))
        beta = float(rng.uniform(0.25, 0.38))
        lq_ir = np.clip(ir_rgb * alpha + beta, 0.0, 1.0).astype(np.float32)
        label = SCENARIOS_OOD[2]
    else:
        # OOD3: Combined motion blur + dark VI + periodic sinusoidal + wide random stripe IR
        length = int(rng.choice([11, 17]))
        angle = float(rng.uniform(-180.0, 180.0))
        v1 = _motion_blur(vi_rgb, length, angle)
        gamma = float(rng.uniform(2.2, 3.2))
        gain = float(rng.uniform(0.25, 0.45))
        lq_vi = np.clip(gain * np.power(np.clip(v1, 1e-4, 1.0), gamma), 0.0, 1.0).astype(np.float32)

        h, w, _ = ir_rgb.shape
        xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        amp = float(rng.uniform(0.05, 0.10))
        freq = float(rng.uniform(12.0, 28.0))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        sin_stripe = amp * np.sin(2.0 * math.pi * freq * xs + phase)
        col_stripe = rng.normal(0.0, float(rng.uniform(0.05, 0.09)), (1, w, 1)).astype(np.float32)
        stripe = np.repeat(sin_stripe + col_stripe, h, axis=0)
        lq_ir = np.clip(ir_rgb + stripe + rng.normal(0.0, 0.01, ir_rgb.shape).astype(np.float32), 0.0, 1.0)
        label = SCENARIOS_OOD[3]
    return lq_ir, lq_vi, label


def _find_aligned_ckpt(runs_dir):
    for rel in [
        "fast_v4_baseline_bal/fast_v4_baseline_bal_final.pth",
        "fast_baseline_aligned/fast_baseline_aligned_final.pth",
    ]:
        p = os.path.join(runs_dir, rel)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError("Could not find aligned baseline checkpoint under runs/")


def run_eval_fmb_ood(seed=2027, workers=8):
    device = torch.device("cuda")
    runs_dir = os.path.join(STAGE1_ROOT, "runs")
    results_dir = os.path.join(STAGE1_ROOT, "results")
    ood_root = os.path.join(runs_dir, "ood_stress_280")
    vis_dir = os.path.join(results_dir, "visuals_ood")
    os.makedirs(ood_root, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    pairs = match_dataset_pairs(os.path.join(TEST_ROOT, "FMB"))
    assert len(pairs) == 280
    rng = np.random.RandomState(seed)

    ood_samples = []
    vis_picks = {}
    for idx, (stem, ir_p, vi_p) in enumerate(pairs):
        ir_rgb = cv2.cvtColor(cv2.imread(ir_p, cv2.IMREAD_COLOR).astype(np.float32) / 255.0, cv2.COLOR_BGR2RGB)
        vi_rgb = cv2.cvtColor(cv2.imread(vi_p, cv2.IMREAD_COLOR).astype(np.float32) / 255.0, cv2.COLOR_BGR2RGB)
        sc_id = idx % 4
        lq_ir, lq_vi, label = make_ood_pair(ir_rgb, vi_rgb, sc_id, rng)
        ood_samples.append((stem, ir_p, vi_p, lq_ir, lq_vi, label))
        if sc_id not in vis_picks:
            vis_picks[sc_id] = idx

    aligned_ckpt = _find_aligned_ckpt(runs_dir)
    models = [
        ("DSPFusion_v1.0_official", "dspf_official", lambda: load_official_dspf(os.path.join(STAGE1_ROOT, "DSPFusion/ckpt"), device), True),
        ("fast_baseline_aligned", "dspf_baseline_aligned", lambda: load_baseline_ckpt(aligned_ckpt, device), True),
        ("full_50k_dspf_df_d32", "dspf_df_v4", lambda: load_df_ckpt("dspf_df_v4", 32, os.path.join(runs_dir, "full_50k_dspf_df_d32/full_50k_dspf_df_d32_final.pth"), device), False),
        ("full_50k_no_sfdpm", "dspf_df_v4", lambda: load_df_ckpt("dspf_df_v4", 32, os.path.join(runs_dir, "full_50k_no_sfdpm/full_50k_no_sfdpm_final.pth"), device), False),
    ]

    per_img_rows = []
    summary_rows = []
    vis_outputs = {idx: {} for idx in vis_picks.values()}

    for m_name, m_arch, loader_fn, use_mm in models:
        fmb_out = os.path.join(ood_root, m_name, "FMB")
        os.makedirs(fmb_out, exist_ok=True)
        m_obj = loader_fn()
        t_sum = 0.0
        tasks = []
        meta = []
        for idx, (stem, ir_p, vi_p, lq_ir, lq_vi, label) in enumerate(ood_samples):
            fused_bgr, dt = infer_single(m_arch, m_obj, lq_ir, lq_vi, device, use_minmax=use_mm)
            t_sum += dt
            dst = os.path.join(fmb_out, f"{stem}.png")
            cv2.imwrite(dst, fused_bgr)
            tasks.append((stem, ir_p, vi_p, dst))
            meta.append((stem, label))
            if idx in vis_outputs:
                vis_outputs[idx][m_name] = fused_bgr
        del m_obj
        torch.cuda.empty_cache()

        res_list = _eval_tasks(tasks, workers=workers)
        m_df = pd.DataFrame(res_list)
        m_df.insert(0, "Scenario", [x[1] for x in meta])
        m_df.insert(0, "Stem", [x[0] for x in meta])
        m_df.insert(0, "Method", m_name)
        per_img_rows.append(m_df)

        avg_t = t_sum / len(ood_samples)
        for sc in SCENARIOS_OOD:
            sub = m_df[m_df["Scenario"] == sc]
            row = {"Method": m_name, "Scenario": sc, "N": int(len(sub))}
            for met in METRICS:
                row[met] = float(sub[met].mean())
            row["Time_s"] = avg_t
            summary_rows.append(row)
        row_all = {"Method": m_name, "Scenario": "ALL_280", "N": int(len(m_df))}
        for met in METRICS:
            row_all[met] = float(m_df[met].mean())
        row_all["Time_s"] = avg_t
        summary_rows.append(row_all)
        print(
            f"[eval_fmb_ood] {m_name:24s} | ALL_280 VIF={row_all['VIF']:.4f} "
            f"Qabf={row_all['Qabf']:.4f} SSIM={row_all['SSIM']:.4f} NABF={row_all['NABF']:.4f}",
            flush=True,
        )

    per_img_df = pd.concat(per_img_rows, ignore_index=True)
    sum_df = pd.DataFrame(summary_rows)
    per_img_df.to_csv(os.path.join(results_dir, "p1_fmb_ood_per_image.csv"), index=False)
    sum_df.to_csv(os.path.join(results_dir, "p1_fmb_ood_280.csv"), index=False)

    # Save visual strips: [OOD_VI | OOD_IR | DSPF_official | Aligned_Base | DSPF_DF_50k | 50k_no_SFDPM]
    col_labels = ["OOD_VI", "OOD_IR", "DSPF_Official", "Aligned_Base", "DSPF-DF_50k", "50k_no_SFDPM"]
    for sc_id, idx in vis_picks.items():
        stem, _, _, lq_ir, lq_vi, label = ood_samples[idx]
        vi_bgr = cv2.cvtColor((lq_vi * 255.0).clip(0, 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
        ir_bgr = cv2.cvtColor((lq_ir * 255.0).clip(0, 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
        raw_panels = [
            vi_bgr,
            ir_bgr,
            vis_outputs[idx]["DSPFusion_v1.0_official"],
            vis_outputs[idx]["fast_baseline_aligned"],
            vis_outputs[idx]["full_50k_dspf_df_d32"],
            vis_outputs[idx]["full_50k_no_sfdpm"],
        ]
        labeled = []
        for p, hdr in zip(raw_panels, col_labels):
            banner = np.zeros((34, p.shape[1], 3), dtype=np.uint8)
            cv2.putText(banner, hdr, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
            labeled.append(np.vstack([banner, p]))
        strip = np.concatenate(labeled, axis=1)
        out_png = os.path.join(vis_dir, f"{label}_{stem}.png")
        cv2.imwrite(out_png, strip)
        nh = int(strip.shape[0] * 1500 / strip.shape[1])
        out_jpg = os.path.join(vis_dir, f"{label}_{stem}.jpg")
        cv2.imwrite(out_jpg, cv2.resize(strip, (1500, nh), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"[eval_fmb_ood] Saved OOD CSVs and 4 visual strips to {vis_dir}", flush=True)


def _eval_real_subset(subset_name, tasks, workers=8):
    def _one(task):
        stem, ir_p, vi_p, f_p = task
        res = eval_single_pair(task)
        fi = cv2.imread(f_p, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        res["LocalContrast"] = compute_niqe_proxy(fi)
        return res

    res_list = [_one(t) for t in tasks] if workers <= 1 else None
    if workers > 1:
        res_base = _eval_tasks(tasks, workers=workers)
        for i, (_, _, _, f_p) in enumerate(tasks):
            fi = cv2.imread(f_p, cv2.IMREAD_GRAYSCALE).astype(np.float32)
            res_base[i]["LocalContrast"] = compute_niqe_proxy(fi)
        res_list = res_base
    return pd.DataFrame(res_list)


def _paired_stats(a, b):
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se = sd_d / math.sqrt(max(1, n))
    ci_low = mean_d - 1.96 * se
    ci_high = mean_d + 1.96 * se
    try:
        from scipy import stats as sp_stats
        t_res = sp_stats.ttest_rel(a, b)
        t_stat = float(t_res.statistic)
        p_t = float(t_res.pvalue)
        nz = diff[diff != 0.0]
        if len(nz) > 0:
            w_res = sp_stats.wilcoxon(a, b)
            p_w = float(w_res.pvalue)
        else:
            p_w = 1.0
    except Exception:
        t_stat = mean_d / (se + 1e-12)
        p_t = math.erfc(abs(t_stat) / math.sqrt(2.0))
        nz = diff[diff != 0.0]
        if len(nz) > 0:
            order = np.argsort(np.abs(nz))
            ranks = np.empty(len(nz), dtype=np.float64)
            ranks[order] = np.arange(1, len(nz) + 1, dtype=np.float64)
            w_plus = float(np.sum(ranks[nz > 0]))
            m = float(len(nz))
            mu = m * (m + 1.0) / 4.0
            sig = math.sqrt(m * (m + 1.0) * (2.0 * m + 1.0) / 24.0) + 1e-12
            p_w = math.erfc(abs(w_plus - mu) / (sig * math.sqrt(2.0)))
        else:
            p_w = 1.0
    return mean_d, ci_low, ci_high, t_stat, p_t, p_w


def run_real_night_and_sig(workers=8):
    runs_dir = os.path.join(STAGE1_ROOT, "runs")
    results_dir = os.path.join(STAGE1_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)

    # 1. Real natural night subsets (zero synthetic degradation)
    fmb_pairs = match_dataset_pairs(os.path.join(TEST_ROOT, "FMB"))
    vi_means = []
    for stem, ir_p, vi_p in fmb_pairs:
        g = cv2.imread(vi_p, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        vi_means.append((stem, ir_p, vi_p, float(np.mean(g))))

    dark_lt25 = [x for x in vi_means if x[3] < 0.25]
    if len(dark_lt25) >= 40:
        fmb_night = dark_lt25
        fmb_rule = "VI_mean<0.25"
    else:
        vi_sorted = sorted(vi_means, key=lambda x: x[3])
        n_q = max(40, int(round(0.25 * len(vi_sorted))))
        fmb_night = vi_sorted[:n_q]
        thresh = fmb_night[-1][3]
        fmb_rule = f"darkest_25pct(mean<={thresh:.4f})"
    print(f"[real_night] FMB-RealNight selected N={len(fmb_night)} via {fmb_rule}", flush=True)

    real_rows = []
    fmb_methods = [
        ("DSPFusion_v1.0_official", os.path.join(STAGE1_ROOT, "outputs", "DSPFusion_v1.0_official", "FMB")),
        ("full_50k_dspf_df_d32", os.path.join(runs_dir, "full_50k_dspf_df_d32", "eval_outputs", "FMB")),
        ("full_50k_no_sfdpm", os.path.join(runs_dir, "full_50k_no_sfdpm", "eval_outputs", "FMB")),
    ]
    for m_name, fmb_dir in fmb_methods:
        fmap = _index_images(fmb_dir)
        tasks = [(stem, ir_p, vi_p, fmap[stem]) for stem, ir_p, vi_p, _ in fmb_night]
        df_m = _eval_real_subset("FMB-RealNight", tasks, workers=workers)
        row = {"Subset": f"FMB-RealNight({fmb_rule})", "Method": m_name, "N": len(tasks)}
        for col in ["EN", "SD", "SF", "AG", "LocalContrast", "MI", "SCD", "VIF", "Qabf", "SSIM", "NABF"]:
            row[col] = float(df_m[col].mean())
        real_rows.append(row)

    # LLVIP-RealNight-500 (native clean night pairs, stride ::6)
    llvip_ir_dir = os.path.join(LLVIP_ROOT, "ir")
    llvip_vi_dir = os.path.join(LLVIP_ROOT, "vi")
    llvip_stems = sorted([os.path.splitext(f)[0] for f in os.listdir(llvip_ir_dir) if f.lower().endswith((".jpg", ".png"))])[::6][:500]
    llvip_ir_map = _index_images(llvip_ir_dir)
    llvip_vi_map = _index_images(llvip_vi_dir)
    llvip_methods = [
        ("CDDFuse", os.path.join(LLVIP_ROOT, "fused_eval/CDDFuse/fused_images/LLVIP_test")),
        ("LAMF", os.path.join(LLVIP_ROOT, "fused_eval/LAMF/fused_images/LLVIP_test")),
        ("DSPFusion_v1.0_official", os.path.join(DET_ROOT, "clean_fused/DSPFusion_v1.0_official")),
        ("full_50k_dspf_df_d32", os.path.join(DET_ROOT, "clean_fused/full_50k_dspf_df_d32")),
        ("full_50k_no_sfdpm", os.path.join(DET_ROOT, "clean_fused/full_50k_no_sfdpm")),
    ]
    for m_name, fused_dir in llvip_methods:
        fmap = _index_images(fused_dir)
        tasks = [(s, llvip_ir_map[s], llvip_vi_map[s], fmap[s]) for s in llvip_stems]
        df_m = _eval_real_subset("LLVIP-RealNight-500", tasks, workers=workers)
        row = {"Subset": "LLVIP-RealNight-500", "Method": m_name, "N": len(tasks)}
        for col in ["EN", "SD", "SF", "AG", "LocalContrast", "MI", "SCD", "VIF", "Qabf", "SSIM", "NABF"]:
            row[col] = float(df_m[col].mean())
        real_rows.append(row)

    real_df = pd.DataFrame(real_rows)
    real_df.to_csv(os.path.join(results_dir, "p1_real_night_eval.csv"), index=False)
    print(f"[real_night] Saved p1_real_night_eval.csv ({len(real_df)} rows)", flush=True)

    # 2. Paired statistical significance across Clean ALL(655), FMB-Deg(280), FMB-OOD(280)
    clean_per_img_path = os.path.join(results_dir, "p1_clean_655_per_image.csv")
    clean_models = [
        ("DSPFusion_v1.0_official", os.path.join(STAGE1_ROOT, "outputs", "DSPFusion_v1.0_official")),
        ("full_50k_dspf_df_d32", os.path.join(runs_dir, "full_50k_dspf_df_d32", "eval_outputs")),
        ("full_50k_no_sfdpm", os.path.join(runs_dir, "full_50k_no_sfdpm", "eval_outputs")),
    ]
    clean_rows = []
    for m_name, m_root in clean_models:
        for ds in TARGET_DATASETS:
            pairs = match_dataset_pairs(os.path.join(TEST_ROOT, ds))
            fmap = _index_images(os.path.join(m_root, ds))
            tasks = [(stem, ir_p, vi_p, fmap[stem]) for stem, ir_p, vi_p in pairs]
            res_list = _eval_tasks(tasks, workers=workers)
            df_c = pd.DataFrame(res_list)
            df_c.insert(0, "Stem", [f"{ds}_{x[0]}" for x in pairs])
            df_c.insert(0, "Dataset", ds)
            df_c.insert(0, "Method", m_name)
            clean_rows.append(df_c)
    clean_df = pd.concat(clean_rows, ignore_index=True)
    clean_df.to_csv(clean_per_img_path, index=False)

    fmb_deg_df = pd.read_csv(os.path.join(results_dir, "p1_fmb_deg_per_image.csv"))
    fmb_ood_df = pd.read_csv(os.path.join(results_dir, "p1_fmb_ood_per_image.csv"))

    sig_rows = []
    benchmarks = [
        ("Clean_ALL_655", clean_df),
        ("FMB_Deg_280", fmb_deg_df),
        ("FMB_OOD_280", fmb_ood_df),
    ]
    comparisons = [
        ("full_50k_dspf_df_d32", "DSPFusion_v1.0_official"),
        ("full_50k_dspf_df_d32", "full_50k_no_sfdpm"),
    ]
    for b_name, b_df in benchmarks:
        for m_a, m_b in comparisons:
            df_a = b_df[b_df["Method"] == m_a].sort_values("Stem").reset_index(drop=True)
            df_b = b_df[b_df["Method"] == m_b].sort_values("Stem").reset_index(drop=True)
            assert list(df_a["Stem"]) == list(df_b["Stem"]), f"Stem mismatch on {b_name}: {m_a} vs {m_b}"
            for met in METRICS:
                a_vals = df_a[met].to_numpy()
                b_vals = df_b[met].to_numpy()
                delta, ci_l, ci_h, t_st, p_t, p_w = _paired_stats(a_vals, b_vals)
                sig_rows.append({
                    "Benchmark": b_name,
                    "Method_A": m_a,
                    "Method_B": m_b,
                    "Metric": met,
                    "N": int(len(a_vals)),
                    "Mean_A": float(np.mean(a_vals)),
                    "Mean_B": float(np.mean(b_vals)),
                    "Delta": delta,
                    "CI95_low": ci_l,
                    "CI95_high": ci_h,
                    "t_stat": t_st,
                    "p_ttest": p_t,
                    "p_wilcoxon": p_w,
                })
    sig_df = pd.DataFrame(sig_rows)
    sig_df.to_csv(os.path.join(results_dir, "p1_paired_significance.csv"), index=False)
    print(f"[paired_sig] Saved p1_paired_significance.csv ({len(sig_df)} rows)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["split_fmb_deg", "eval_fmb_ood", "real_night_and_sig", "all"], required=True)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.mode in ("split_fmb_deg", "all"):
        run_split_fmb_deg(workers=args.workers)
    if args.mode in ("eval_fmb_ood", "all"):
        run_eval_fmb_ood(seed=args.seed, workers=args.workers)
    if args.mode in ("real_night_and_sig", "all"):
        run_real_night_and_sig(workers=args.workers)


if __name__ == "__main__":
    main()
