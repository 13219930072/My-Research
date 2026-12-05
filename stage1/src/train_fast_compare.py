import os
import sys
import time
import random
import argparse
import yaml
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
STAGE1_ROOT = os.path.dirname(CUR_DIR)
DSPF_ROOT = os.path.join(STAGE1_ROOT, "DSPFusion")
sys.path.insert(0, CUR_DIR)
sys.path.insert(0, STAGE1_ROOT)
sys.path.insert(0, DSPF_ROOT)

from degradation_aug import OnlineDegradationMSRS
from dspf_df_arch import DSPFDFNet, DSPFDFNetV2, DSPFDFNetV4
from losses_df import DSPFDFLoss, DSPFDFLossV2, DSPFDFLossV3, DSPFDFLossV4
from eval_unified import match_dataset_pairs, evaluate_folder, TEST_ROOT


def build_df_arch_kwargs(args, arch):
    if arch in ("dspf_df_v4", "dspf_df_v5"):
        kw = {
            "use_sfdpm": not getattr(args, "no_sfdpm", False),
            "use_rectifier": not getattr(args, "no_rectifier", False),
            "use_dghfi_retinex": not getattr(args, "no_dghfi_retinex", False),
            "use_stripe_gate": (arch == "dspf_df_v5" and not getattr(args, "no_stripe", False)),
            "use_dcgf": not getattr(args, "no_dcgf", False),
            "use_deggate": not getattr(args, "no_deggate", False),
            "use_semmod": not getattr(args, "no_semmod", False),
            "use_freq_decouple": not getattr(args, "no_freq_decouple", False),
        }
        if getattr(args, "no_dghfi", False):
            kw["use_dghfi"] = False
        if getattr(args, "no_retinex", False):
            kw["use_retinex"] = False
        return kw
    return {}


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_dspf_baseline(device):
    import DSPF
    from basicsr.archs import build_network
    from basicsr.losses import build_loss
    from ldm.cddpm import DDPM

    with open(os.path.join(DSPF_ROOT, "options/train/DSPF_S2.yml"), "r") as f:
        opt = yaml.safe_load(f)

    net_dp = build_network(opt["network_dp"]).to(device)
    net_sp = build_network(opt["network_sp"]).to(device)
    net_g = build_network(opt["network_g"]).to(device)
    net_dm = build_network(opt["network_dm"]).to(device)
    diffusion = DDPM(
        denoise=net_dm,
        n_feats=opt["network_g"]["embed_dim"],
        group=opt["network_g"]["group"],
        linear_start=opt["diffusion_schedule"]["linear_start"],
        linear_end=opt["diffusion_schedule"]["linear_end"],
        timesteps=opt["diffusion_schedule"]["timesteps"],
    ).to(device)
    cri_fusion = build_loss({"type": "fusion_loss"}).to(device)
    cri_contra = build_loss({"type": "Contrastive_loss"}).to(device)
    return {
        "net_dp": net_dp,
        "net_sp": net_sp,
        "net_g": net_g,
        "net_dm": net_dm,
        "diffusion": diffusion,
        "cri_fusion": cri_fusion,
        "cri_contra": cri_contra,
    }


def eval_fast_checkpoint(arch, model_obj, out_root, datasets, device, use_minmax=False):
    os.makedirs(out_root, exist_ok=True)
    timing = {}
    for ds_name in datasets:
        pairs = match_dataset_pairs(os.path.join(TEST_ROOT, ds_name))
        ds_out = os.path.join(out_root, ds_name)
        os.makedirs(ds_out, exist_ok=True)
        t_total = 0.0
        for stem, ir_path, vi_path in pairs:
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
                if arch in ("dspf_baseline", "dspf_baseline_aligned"):
                    sp_lq = model_obj["net_sp"](torch.cat([ir_p, vi_p], dim=1))
                    dp_ir, _ = model_obj["net_dp"](ir_p)
                    dp_vi, _ = model_obj["net_dp"](vi_p)
                    cond = torch.cat([sp_lq, dp_ir, dp_vi], dim=-1)
                    sp = model_obj["diffusion"](ir_t, vi_t, cond)
                    out = model_obj["net_g"](ir_p, vi_p, dp_ir, dp_vi, sp)["fusion"]
                else:
                    out = model_obj(ir_p, vi_p)["fusion"]
                torch.cuda.synchronize()
                t_total += time.perf_counter() - t0

            if use_minmax:
                out = (out - out.min()) / (out.max() - out.min() + 1e-8)
            out = out[:, :, :h, :w]
            out_np = (out.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).round().astype(np.uint8)
            out_bgr = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(ds_out, f"{stem}.png"), out_bgr)
        timing[ds_name] = t_total / max(1, len(pairs))
    return timing


def train(args):
    set_seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    ds = OnlineDegradationMSRS(
        patch_size=args.patch_size,
        seed=args.seed,
        return_contrastive=(args.arch == "dspf_baseline_aligned"),
        balanced=args.balanced,
        clean_only=args.clean_only,
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )

    os.makedirs(args.save_dir, exist_ok=True)
    log_path = os.path.join(args.save_dir, "train.log")

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log(f"=== Start {args.run_name} | arch={args.arch} | iters={args.total_iters} | bs={args.batch_size} | seed={args.seed} ===")

    if args.eval_only:
        assert args.ckpt and os.path.isfile(args.ckpt), f"Missing checkpoint: {args.ckpt}"
        ckpt = torch.load(args.ckpt, map_location=device)
        if args.arch in ("dspf_baseline", "dspf_baseline_aligned"):
            eval_obj = build_dspf_baseline(device)
            for k in ["net_dp", "net_sp", "net_g", "net_dm"]:
                eval_obj[k].load_state_dict(ckpt[k])
                eval_obj[k].eval()
            eval_obj["diffusion"].eval()
            use_minmax = True
        elif args.arch in ("dspf_df_v4", "dspf_df_v5"):
            arch_kwargs = dict(ckpt.get("arch_kwargs", {}))
            if not arch_kwargs:
                arch_kwargs = build_df_arch_kwargs(args, args.arch)
            dim = ckpt.get("dim", args.dim)
            eval_obj = DSPFDFNetV4(dim=dim, num_blocks=(1, 2, 2, 2), heads=(1, 2, 4, 4), **arch_kwargs).to(device)
            eval_obj.load_state_dict(ckpt["model"])
            eval_obj.eval()
            use_minmax = False
        elif args.arch == "dspf_df_v1":
            eval_obj = DSPFDFNet(dim=args.dim, num_blocks=(1, 2, 2, 2), heads=(1, 2, 4, 4)).to(device)
            eval_obj.load_state_dict(ckpt["model"])
            eval_obj.eval()
            use_minmax = False
        else:
            eval_obj = DSPFDFNetV2(dim=args.dim, num_blocks=(1, 2, 2, 2), heads=(1, 2, 4, 4)).to(device)
            eval_obj.load_state_dict(ckpt["model"])
            eval_obj.eval()
            use_minmax = False
        ds_list = args.eval_datasets
        tag = args.out_tag if args.out_tag else "full"
        fused_root = os.path.join(args.save_dir, f"eval_outputs_{tag}")
        csv_path = args.out_csv if args.out_csv else os.path.join(args.save_dir, f"{args.run_name}_{tag}.csv")
        timing = eval_fast_checkpoint(args.arch, eval_obj, fused_root, ds_list, device, use_minmax=use_minmax)
        evaluate_folder(fused_root, args.run_name, csv_path, datasets=ds_list, timing=timing, workers=args.eval_workers)
        log(f"Full evaluation saved to {csv_path}")
        return

    t_start = time.time()
    step = 0

    if args.arch in ("dspf_baseline", "dspf_baseline_aligned"):
        m = build_dspf_baseline(device)
        net_dp, net_sp, net_g, diffusion, cri_fusion, cri_contra = (
            m["net_dp"], m["net_sp"], m["net_g"], m["diffusion"], m["cri_fusion"], m["cri_contra"]
        )
        s1_iters = int(args.total_iters * 0.65)
        s2_iters = args.total_iters - s1_iters

        opt_s1 = torch.optim.AdamW(
            list(net_dp.parameters()) + list(net_sp.parameters()) + list(net_g.parameters()),
            lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.999),
        )
        sched_s1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s1, T_max=max(1, s1_iters), eta_min=1e-6)
        opt_s2 = torch.optim.AdamW(diffusion.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.999))
        sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s2, T_max=max(1, s2_iters), eta_min=1e-6)

        while step < args.total_iters:
            for batch in loader:
                if step >= args.total_iters:
                    break
                step += 1
                lq_ir = batch["lq_ir"].to(device, non_blocking=True)
                lq_vi = batch["lq_vi"].to(device, non_blocking=True)
                gt_ir = batch["gt_ir"].to(device, non_blocking=True)
                gt_vi = batch["gt_vi"].to(device, non_blocking=True)

                if step <= s1_iters:
                    net_dp.train(); net_sp.train(); net_g.train()
                    opt_s1.zero_grad()
                    sp_gt = net_sp(torch.cat([gt_ir, gt_vi], dim=1))
                    dp_ir, dt_ir = net_dp(lq_ir)
                    dp_vi, dt_vi = net_dp(lq_vi)
                    res = net_g(lq_ir, lq_vi, dp_ir, dp_vi, sp_gt)
                    l_dict, _ = cri_fusion(res["fusion"], gt_ir, gt_vi)
                    loss = l_dict["loss_fusion"]
                    l_contra_val = 0.0
                    if args.arch == "dspf_baseline_aligned":
                        pos_ir = batch["pos_ir"].to(device, non_blocking=True)
                        pos_vi = batch["pos_vi"].to(device, non_blocking=True)
                        neg = batch["neg"].to(device, non_blocking=True)
                        pos_irs = torch.cat(pos_ir.chunk(3, dim=1), dim=0)
                        pos_vis = torch.cat(pos_vi.chunk(3, dim=1), dim=0)
                        negs = torch.cat(neg.chunk(6, dim=1), dim=0)
                        _, dt_ir_pos = net_dp(pos_irs)
                        _, dt_vi_pos = net_dp(pos_vis)
                        _, dt_neg = net_dp(negs)
                        l_contra = cri_contra(
                            dt_ir, dt_vi,
                            dt_ir_pos.chunk(3, dim=0),
                            dt_vi_pos.chunk(3, dim=0),
                            dt_neg.chunk(6, dim=0),
                        )
                        loss = loss + l_contra
                        l_contra_val = l_contra.item()
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        list(net_dp.parameters()) + list(net_sp.parameters()) + list(net_g.parameters()), 0.01
                    )
                    opt_s1.step()
                    sched_s1.step()
                    phase = "S1"
                else:
                    net_dp.eval(); net_sp.eval(); net_g.eval(); diffusion.train()
                    for p in list(net_dp.parameters()) + list(net_sp.parameters()) + list(net_g.parameters()):
                        p.requires_grad = False
                    opt_s2.zero_grad()
                    with torch.no_grad():
                        sp_lq = net_sp(torch.cat([lq_ir, lq_vi], dim=1))
                        sp_gt = net_sp(torch.cat([gt_ir, gt_vi], dim=1))
                        dp_ir, _ = net_dp(lq_ir)
                        dp_vi, _ = net_dp(lq_vi)
                    cond = torch.cat([sp_lq, dp_ir, dp_vi], dim=-1)
                    sp_pred, _ = diffusion(lq_ir, lq_vi, cond, sp_gt)
                    res = net_g(lq_ir, lq_vi, dp_ir, dp_vi, sp_pred)
                    l_dict, _ = cri_fusion(res["fusion"], gt_ir, gt_vi)
                    l_diff = 10.0 * F.l1_loss(sp_gt, sp_pred)
                    loss = l_dict["loss_fusion"] + l_diff
                    l_contra_val = 0.0
                    loss.backward()
                    nn.utils.clip_grad_norm_(diffusion.parameters(), 0.01)
                    opt_s2.step()
                    sched_s2.step()
                    phase = "S2"

                if step % args.log_freq == 0 or step == 1 or step == args.total_iters:
                    elapsed = time.time() - t_start
                    log(
                        f"[{phase}] step={step}/{args.total_iters} loss={loss.item():.4f} "
                        f"fusion={l_dict['loss_fusion'].item():.4f} contra={l_contra_val:.4f} elapsed={elapsed:.1f}s"
                    )

        ckpt_path = os.path.join(args.save_dir, f"{args.run_name}_final.pth")
        torch.save({
            "net_dp": net_dp.state_dict(),
            "net_sp": net_sp.state_dict(),
            "net_g": net_g.state_dict(),
            "net_dm": m["net_dm"].state_dict(),
        }, ckpt_path)
        net_dp.eval(); net_sp.eval(); net_g.eval(); diffusion.eval()
        eval_obj = m
        use_minmax = True
    else:
        arch_kwargs = build_df_arch_kwargs(args, args.arch)
        if args.arch in ("dspf_df_v4", "dspf_df_v5"):
            model = DSPFDFNetV4(dim=args.dim, num_blocks=(1, 2, 2, 2), heads=(1, 2, 4, 4), **arch_kwargs).to(device)
            if args.use_orig_loss:
                import DSPF
                from basicsr.losses import build_loss
                cri_orig = build_loss({"type": "fusion_loss"}).to(device)
                ce_fn = nn.CrossEntropyLoss().to(device)
                class OrigLossWrapper(nn.Module):
                    def forward(self, out_dict, gt_ir, gt_vi, ir_deg=None, vi_deg=None):
                        ld, _ = cri_orig(out_dict["fusion"], gt_ir, gt_vi)
                        l_fus = ld["loss_fusion"]
                        l_rect = torch.tensor(0.0, device=gt_ir.device)
                        if out_dict.get("sp_gt") is not None:
                            sp_h, sp_g = out_dict["sp_hat"], out_dict["sp_gt"]
                            l_rect = 0.5 * F.l1_loss(sp_h, sp_g) + (1.0 - F.cosine_similarity(sp_h, sp_g, dim=-1).mean())
                        l_deg = torch.tensor(0.0, device=gt_ir.device)
                        if vi_deg is not None:
                            l_deg = l_deg + ce_fn(out_dict["deg_logits_vi"], vi_deg)
                        if ir_deg is not None:
                            l_deg = l_deg + ce_fn(out_dict["deg_logits_ir"], ir_deg)
                        tot = l_fus + 1.0 * l_rect + 0.2 * l_deg
                        return tot, {"total": tot.item(), "int": l_fus.item(), "ssim": 0.0, "grad": 0.0, "rect": l_rect.item(), "deg": l_deg.item(), "stripe": 0.0}
                criterion = OrigLossWrapper()
            else:
                criterion = DSPFDFLossV4(
                    use_stripe_loss=(args.arch == "dspf_df_v5" and not args.no_stripe),
                    use_freqloss=not args.no_freqloss,
                ).to(device)
        elif args.arch == "dspf_df_v3":
            model = DSPFDFNetV2(dim=args.dim, num_blocks=(1, 2, 2, 2), heads=(1, 2, 4, 4)).to(device)
            criterion = DSPFDFLossV3().to(device)
        elif args.arch == "dspf_df_v2":
            model = DSPFDFNetV2(dim=args.dim, num_blocks=(1, 2, 2, 2), heads=(1, 2, 4, 4)).to(device)
            criterion = DSPFDFLossV2().to(device)
        else:
            model = DSPFDFNet(dim=args.dim, num_blocks=(1, 2, 2, 2), heads=(1, 2, 4, 4)).to(device)
            criterion = DSPFDFLoss().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.total_iters), eta_min=1e-6)

        while step < args.total_iters:
            for batch in loader:
                if step >= args.total_iters:
                    break
                step += 1
                lq_ir = batch["lq_ir"].to(device, non_blocking=True)
                lq_vi = batch["lq_vi"].to(device, non_blocking=True)
                gt_ir = batch["gt_ir"].to(device, non_blocking=True)
                gt_vi = batch["gt_vi"].to(device, non_blocking=True)
                ir_deg = batch["ir_deg"].to(device, non_blocking=True)
                vi_deg = batch["vi_deg"].to(device, non_blocking=True)

                model.train()
                opt.zero_grad()
                out = model(lq_ir, lq_vi, gt_ir, gt_vi)
                loss, info = criterion(out, gt_ir, gt_vi, ir_deg=ir_deg, vi_deg=vi_deg)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                sched.step()

                if step % args.log_freq == 0 or step == 1 or step == args.total_iters:
                    elapsed = time.time() - t_start
                    log(
                        f"[DF] step={step}/{args.total_iters} loss={info['total']:.4f} "
                        f"int={info['int']:.4f} ssim={info['ssim']:.4f} grad={info['grad']:.4f} "
                        f"rect={info['rect']:.4f} deg={info['deg']:.4f} "
                        f"stripe={info.get('stripe', 0.0):.4f} elapsed={elapsed:.1f}s"
                    )

                if args.save_every > 0 and step % args.save_every == 0 and step < args.total_iters:
                    inter_path = os.path.join(args.save_dir, f"{args.run_name}_step{step}.pth")
                    torch.save({
                        "model": model.state_dict(),
                        "arch": args.arch,
                        "dim": args.dim,
                        "arch_kwargs": arch_kwargs,
                        "step": step,
                    }, inter_path)

        ckpt_path = os.path.join(args.save_dir, f"{args.run_name}_final.pth")
        torch.save({
            "model": model.state_dict(),
            "arch": args.arch,
            "dim": args.dim,
            "arch_kwargs": arch_kwargs,
            "step": step,
        }, ckpt_path)
        model.eval()
        eval_obj = model
        use_minmax = False

    if not args.skip_eval:
        ds_list = args.eval_datasets
        fused_root = os.path.join(args.save_dir, "eval_outputs")
        csv_path = os.path.join(args.save_dir, f"{args.run_name}_eval.csv")
        timing = eval_fast_checkpoint(args.arch, eval_obj, fused_root, ds_list, device, use_minmax=use_minmax)
        evaluate_folder(fused_root, args.run_name, csv_path, datasets=ds_list, timing=timing, workers=args.eval_workers)
        log(f"Evaluation saved to {csv_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arch",
        choices=["dspf_baseline", "dspf_baseline_aligned", "dspf_df_v1", "dspf_df_v2", "dspf_df_v3", "dspf_df_v4", "dspf_df_v5"],
        required=True,
    )
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--total_iters", type=int, default=6000)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--patch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--dim", type=int, default=24)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--eval_workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_freq", type=int, default=200)
    ap.add_argument("--save_every", type=int, default=0)
    ap.add_argument("--eval_datasets", nargs="*", default=["TNO", "FMB"])
    ap.add_argument("--skip_eval", action="store_true")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--balanced", action="store_true")
    ap.add_argument("--clean_only", action="store_true")
    ap.add_argument("--no_sfdpm", action="store_true")
    ap.add_argument("--no_rectifier", action="store_true")
    ap.add_argument("--no_dghfi_retinex", action="store_true")
    ap.add_argument("--no_dghfi", action="store_true")
    ap.add_argument("--no_retinex", action="store_true")
    ap.add_argument("--no_dcgf", action="store_true")
    ap.add_argument("--no_deggate", action="store_true")
    ap.add_argument("--no_semmod", action="store_true")
    ap.add_argument("--no_freq_decouple", action="store_true")
    ap.add_argument("--no_freqloss", action="store_true")
    ap.add_argument("--use_orig_loss", action="store_true")
    ap.add_argument("--no_stripe", action="store_true")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out_tag", default="")
    ap.add_argument("--out_csv", default="")
    args = ap.parse_args()
    train(args)
