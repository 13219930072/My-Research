import os
import sys
import cv2
import numpy as np
import torch

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
STAGE1_ROOT = os.path.dirname(CUR_DIR)
DSPF_ROOT = os.path.join(STAGE1_ROOT, "DSPFusion")
sys.path.insert(0, CUR_DIR)
sys.path.insert(0, STAGE1_ROOT)
sys.path.insert(0, DSPF_ROOT)

from degradation_aug import OnlineDegradationMSRS
from eval_unified import evaluate_folder
from train_fast_compare import eval_fast_checkpoint
from eval_degraded_stress import load_official_dspf, load_df_ckpt, infer_single, make_degraded_pair
from gen_llvip_fused import match_llvip_stems


def main():
    device = torch.device("cuda")
    results_dir = os.path.join(STAGE1_ROOT, "results")
    runs_dir = os.path.join(STAGE1_ROOT, "runs")
    det_deg_dir = os.path.join(STAGE1_ROOT, "detection_eval", "llvip_degraded_500")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(det_deg_dir, exist_ok=True)

    full50k_ckpt = os.path.join(runs_dir, "full_50k_dspf_df_d32", "full_50k_dspf_df_d32_final.pth")
    official_dir = os.path.join(STAGE1_ROOT, "DSPFusion", "ckpt")
    ds_list = ["TNO", "RoadScene", "M3FD", "FMB"]

    # 1. Clean 655 2x2 min-max decoupling
    df_model = load_df_ckpt("dspf_df_v4", 32, full50k_ckpt, device)
    out_df_mm = os.path.join(runs_dir, "p0_full50k_minmax_655")
    timing_df = eval_fast_checkpoint("dspf_df_v4", df_model, out_df_mm, ds_list, device, use_minmax=True)
    evaluate_folder(out_df_mm, "full_50k_plus_minmax", os.path.join(results_dir, "p0_full50k_minmax_655.csv"), datasets=ds_list, timing=timing_df, workers=8)
    del df_model
    torch.cuda.empty_cache()

    off_model = load_official_dspf(official_dir, device)
    out_off_nomm = os.path.join(runs_dir, "p0_dspf_official_nominmax_655")
    timing_off = eval_fast_checkpoint("dspf_baseline", off_model, out_off_nomm, ds_list, device, use_minmax=False)
    evaluate_folder(out_off_nomm, "DSPFusion_official_no_minmax", os.path.join(results_dir, "p0_dspf_official_nominmax_655.csv"), datasets=ds_list, timing=timing_off, workers=8)
    del off_model
    torch.cuda.empty_cache()

    # 2. Generate LLVIP-Degraded (500 pairs, seed=2026) under flipped min-max settings
    pairs = match_llvip_stems()[::6][:500]
    assert len(pairs) == 500
    deg_helper = OnlineDegradationMSRS(patch_size=128, seed=2026)
    rng = np.random.RandomState(2026)
    samples = []
    for idx, (stem, ir_p, vi_p, _) in enumerate(pairs):
        ir_rgb = cv2.cvtColor(cv2.imread(ir_p, cv2.IMREAD_COLOR).astype(np.float32) / 255.0, cv2.COLOR_BGR2RGB)
        vi_rgb = cv2.cvtColor(cv2.imread(vi_p, cv2.IMREAD_COLOR).astype(np.float32) / 255.0, cv2.COLOR_BGR2RGB)
        lq_ir, lq_vi, _ = make_degraded_pair(deg_helper, ir_rgb, vi_rgb, idx % 4, rng)
        samples.append((stem, lq_ir, lq_vi))

    for name, arch, loader_fn, use_mm in [
        ("full_50k_plus_minmax", "dspf_df_v4", lambda: load_df_ckpt("dspf_df_v4", 32, full50k_ckpt, device), True),
        ("DSPFusion_official_no_minmax", "dspf_official", lambda: load_official_dspf(official_dir, device), False),
    ]:
        out_dir = os.path.join(det_deg_dir, name)
        os.makedirs(out_dir, exist_ok=True)
        m_obj = loader_fn()
        for stem, lq_ir, lq_vi in samples:
            dst = os.path.join(out_dir, f"{stem}.png")
            if os.path.exists(dst):
                continue
            bgr, _ = infer_single(arch, m_obj, lq_ir, lq_vi, device, use_minmax=use_mm)
            cv2.imwrite(dst, bgr)
        del m_obj
        torch.cuda.empty_cache()
        print(f"[P0-1] generated {name} (use_minmax={use_mm})", flush=True)


if __name__ == "__main__":
    main()
