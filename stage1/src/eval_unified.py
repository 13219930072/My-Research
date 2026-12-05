import os
import sys
import time
import math
import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

# Read-only import of authoritative Evaluator and img_read_save
MY_CDDFUSE_ROOT = "/home/hyhz/HT/code/MY-CDDFuse"
sys.path.insert(0, MY_CDDFUSE_ROOT)
sys.path.insert(0, os.path.join(MY_CDDFUSE_ROOT, "utils"))
from Evaluator import Evaluator
from img_read_save import image_read_cv2

DSPF_ROOT = "/home/hyhz/HT/HT-Neon-improve/stage1_fusion_2026/DSPFusion"
TEST_ROOT = "/home/hyhz/HT/test_img"
TARGET_DATASETS = ["TNO", "RoadScene", "M3FD", "FMB"]


def match_dataset_pairs(ds_dir):
    ir_dir = os.path.join(ds_dir, "ir")
    vi_dir = os.path.join(ds_dir, "vi")
    ir_files = sorted(os.listdir(ir_dir))
    vi_map = {os.path.splitext(f)[0]: f for f in os.listdir(vi_dir)}
    pairs = []
    for ir_name in ir_files:
        stem = os.path.splitext(ir_name)[0]
        if stem in vi_map:
            pairs.append((stem, os.path.join(ir_dir, ir_name), os.path.join(vi_dir, vi_map[stem])))
    return pairs


def compute_nabf(image_F, image_A, image_B):
    """Petrovic N^{AB/F} noise/artifact ratio (lower is better)."""
    gA, aA = Evaluator.Qabf_getArray(image_A)
    gB, aB = Evaluator.Qabf_getArray(image_B)
    gF, aF = Evaluator.Qabf_getArray(image_F)
    Tg, kg, Dg = 0.9994, -15, 0.5
    Ta, ka, Da = 0.9879, -22, 0.8

    def _q(aX, gX):
        g_ratio = np.zeros_like(gX)
        m1 = gX > gF
        m2 = gX < gF
        m3 = (gX == gF) & (gX > 0)
        g_ratio[m1] = gF[m1] / (gX[m1] + 1e-12)
        g_ratio[m2] = gX[m2] / (gF[m2] + 1e-12)
        g_ratio[m3] = 1.0
        a_diff = 1.0 - np.abs(aX - aF) / (math.pi / 2.0)
        qg = Tg / (1.0 + np.exp(kg * (g_ratio - Dg)))
        qa = Ta / (1.0 + np.exp(ka * (a_diff - Da)))
        return qg * qa

    QAF = _q(aA, gA)
    QBF = _q(aB, gB)
    wtA = gA
    wtB = gB
    wt_max = np.maximum(wtA, wtB)
    # Artifact mask where fused gradient exceeds both source gradients
    am = (gF > gA) & (gF > gB)
    NA = np.where(am, (2.0 - QAF - QBF) * wt_max, 0.0)
    deno = np.sum(wtA + wtB) + 1e-12
    return float(np.sum(NA) / deno)


def compute_niqe_proxy(img):
    """Lightweight NSS / local-contrast-normalized sharpness & noise balance proxy (or brisque if available)."""
    # Local mean & variance (7x7 Gaussian) for MSCN kurtosis/variance stability
    mu = cv2.GaussianBlur(img, (7, 7), 7.0 / 6.0)
    mu_sq = mu * mu
    sigma = np.sqrt(np.maximum(cv2.GaussianBlur(img * img, (7, 7), 7.0 / 6.0) - mu_sq, 0.0))
    mscn = (img - mu) / (sigma + 1.0)
    return float(np.mean(sigma))  # Local structure contrast


def eval_single_pair(task):
    stem, ir_path, vi_path, fused_path = task
    ir = image_read_cv2(ir_path, "GRAY")
    vi = image_read_cv2(vi_path, "GRAY")
    fi = image_read_cv2(fused_path, "GRAY")
    res = {}
    res["EN"] = float(Evaluator.EN(fi))
    res["SD"] = float(Evaluator.SD(fi))
    res["SF"] = float(Evaluator.SF(fi))
    res["MI"] = float(Evaluator.MI(fi, ir, vi))
    res["SCD"] = float(Evaluator.SCD(fi, ir, vi))
    res["VIF"] = float(Evaluator.VIFF(fi, ir, vi))
    res["Qabf"] = float(Evaluator.Qabf(fi, ir, vi))
    try:
        res["SSIM"] = float(Evaluator.SSIM(fi, ir, vi))
    except Exception:
        res["SSIM"] = 0.0
    res["AG"] = float(Evaluator.AG(fi))
    res["NABF"] = compute_nabf(fi, ir, vi)
    return res


def run_dspfusion_inference(out_root, gpu="0", datasets=None):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    sys.path.insert(0, DSPF_ROOT)
    import DSPF
    from basicsr.archs import build_network
    from ldm.cddpm import DDPM

    with open(os.path.join(DSPF_ROOT, "options/test/DSPF_S2.yml"), "r") as f:
        opt = yaml.safe_load(f)

    device = "cuda"
    net_dp = build_network(opt["network_dp"]).to(device).eval()
    net_sp = build_network(opt["network_sp"]).to(device).eval()
    net_g = build_network(opt["network_g"]).to(device).eval()
    net_dm = build_network(opt["network_dm"]).to(device).eval()

    def _load(net, rel_path):
        ckpt = torch.load(os.path.join(DSPF_ROOT, rel_path), map_location="cpu")
        if "params" in ckpt:
            ckpt = ckpt["params"]
        ckpt = {k: v for k, v in ckpt.items() if k not in ("total_ops", "total_params") and not k.endswith((".total_ops", ".total_params"))}
        net.load_state_dict(ckpt, strict=True)

    _load(net_dp, "ckpt/net_dp.pth")
    _load(net_sp, "ckpt/net_sp.pth")
    _load(net_g, "ckpt/net_g.pth")
    _load(net_dm, "ckpt/net_dm.pth")

    diffusion = DDPM(
        denoise=net_dm,
        n_feats=opt["network_g"]["embed_dim"],
        group=opt["network_g"]["group"],
        linear_start=opt["diffusion_schedule"]["linear_start"],
        linear_end=opt["diffusion_schedule"]["linear_end"],
        timesteps=opt["diffusion_schedule"]["timesteps"],
    ).to(device).eval()

    torch.manual_seed(100)
    torch.cuda.manual_seed_all(100)

    ds_list = datasets or TARGET_DATASETS
    timing = {}
    for ds_name in ds_list:
        pairs = match_dataset_pairs(os.path.join(TEST_ROOT, ds_name))
        ds_out = os.path.join(out_root, ds_name)
        os.makedirs(ds_out, exist_ok=True)
        t_total = 0.0
        for stem, ir_path, vi_path in tqdm(pairs, desc=f"Infer {ds_name}", ncols=80):
            ir_bgr = cv2.imread(ir_path, cv2.IMREAD_COLOR).astype(np.float32) / 255.0
            vi_bgr = cv2.imread(vi_path, cv2.IMREAD_COLOR).astype(np.float32) / 255.0
            ir_rgb = cv2.cvtColor(ir_bgr, cv2.COLOR_BGR2RGB)
            vi_rgb = cv2.cvtColor(vi_bgr, cv2.COLOR_BGR2RGB)
            ir_t = torch.from_numpy(ir_rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
            vi_t = torch.from_numpy(vi_rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)

            _, _, h, w = ir_t.shape
            pad_h = (8 - h % 8) % 8
            pad_w = (8 - w % 8) % 8
            ir_p = F.pad(ir_t, (0, pad_w, 0, pad_h), "reflect")
            vi_p = F.pad(vi_t, (0, pad_w, 0, pad_h), "reflect")

            with torch.no_grad():
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                sp_lq = net_sp(torch.cat([ir_p, vi_p], dim=1))
                dp_ir, _ = net_dp(ir_p)
                dp_vi, _ = net_dp(vi_p)
                cond = torch.cat([sp_lq, dp_ir, dp_vi], dim=-1)
                sp = diffusion(ir_t, vi_t, cond)
                out = net_g(ir_p, vi_p, dp_ir, dp_vi, sp)["fusion"]
                torch.cuda.synchronize()
                t_total += time.perf_counter() - t0

            out = out[:, :, :h, :w]
            out = (out - out.min()) / (out.max() - out.min() + 1e-8)
            out_np = (out.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).round().astype(np.uint8)
            out_bgr = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(ds_out, f"{stem}.png"), out_bgr)
        timing[ds_name] = t_total / max(1, len(pairs))
    return timing


def evaluate_folder(fused_root, model_name, out_csv, datasets=None, timing=None, workers=16):
    ds_list = datasets or TARGET_DATASETS
    rows = []
    all_pair_metrics = []
    for ds_name in ds_list:
        pairs = match_dataset_pairs(os.path.join(TEST_ROOT, ds_name))
        tasks = [(stem, ir_p, vi_p, os.path.join(fused_root, ds_name, f"{stem}.png")) for stem, ir_p, vi_p in pairs]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(eval_single_pair, tasks, chunksize=8))
        all_pair_metrics.extend(results)
        row = OrderedDict(Model=model_name, Dataset=ds_name, N=len(results))
        keys = ["EN", "SD", "SF", "MI", "SCD", "VIF", "Qabf", "SSIM", "AG", "NABF"]
        for k in keys:
            row[k] = float(np.mean([r[k] for r in results]))
        row["SSIM_uni"] = row["SSIM"] / 2.0
        row["Time_s"] = timing.get(ds_name, np.nan) if timing else np.nan
        rows.append(row)

    df = pd.DataFrame(rows)
    # 4-dataset macro mean & ALL micro mean
    macro = OrderedDict(Model=model_name, Dataset="Macro4", N=sum(r["N"] for r in rows))
    micro = OrderedDict(Model=model_name, Dataset="ALL", N=len(all_pair_metrics))
    for k in ["EN", "SD", "SF", "MI", "SCD", "VIF", "Qabf", "SSIM", "AG", "NABF", "SSIM_uni"]:
        macro[k] = float(df[k].mean())
        if k == "SSIM_uni":
            micro[k] = micro["SSIM"] / 2.0
        else:
            micro[k] = float(np.mean([r[k] for r in all_pair_metrics]))
    macro["Time_s"] = float(df["Time_s"].mean())
    micro["Time_s"] = float(np.average(df["Time_s"], weights=df["N"])) if timing else np.nan
    df_out = pd.concat([df, pd.DataFrame([macro, micro])], ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    print(df_out.to_string(index=False))
    return df_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dspf_official", "folder"], default="dspf_official")
    ap.add_argument("--name", default="DSPFusion_v1.0_official")
    ap.add_argument("--fused_root", default="/home/hyhz/HT/HT-Neon-improve/stage1_fusion_2026/outputs/DSPFusion_v1.0_official")
    ap.add_argument("--out_csv", default="/home/hyhz/HT/HT-Neon-improve/stage1_fusion_2026/results/DSPFusion_v1.0_official_655.csv")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    timing = None
    if args.mode == "dspf_official":
        timing = run_dspfusion_inference(args.fused_root, gpu=args.gpu, datasets=args.datasets)
    evaluate_folder(args.fused_root, args.name, args.out_csv, datasets=args.datasets, timing=timing, workers=args.workers)
