import argparse
import csv
import os
import sys
import time
import torch
from thop import profile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dspf_df_arch import DSPFDFNet, DSPFDFNetV2, DSPFDFNetV4


def measure(arch="dspf_df_v2", dim=32, use_sfdpm=True, use_rectifier=True,
            use_dghfi_retinex=True, use_stripe_gate=False,
            use_dghfi=None, use_retinex=None, use_dcgf=True,
            use_deggate=True, use_semmod=True, use_freq_decouple=True,
            csv_out="", run_name=""):
    device = "cuda"
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    if arch in ("dspf_df_v4", "dspf_df_v5"):
        model = DSPFDFNetV4(
            dim=dim, num_blocks=(1, 2, 2, 2), heads=(1, 2, 4, 4),
            use_sfdpm=use_sfdpm, use_rectifier=use_rectifier,
            use_dghfi_retinex=use_dghfi_retinex,
            use_stripe_gate=(arch == "dspf_df_v5" and use_stripe_gate),
            use_dghfi=use_dghfi, use_retinex=use_retinex, use_dcgf=use_dcgf,
            use_deggate=use_deggate, use_semmod=use_semmod, use_freq_decouple=use_freq_decouple,
        ).to(device).eval()
    elif arch == "dspf_df_v2":
        model = DSPFDFNetV2(dim=dim, num_blocks=(1, 2, 2, 2), heads=(1, 2, 4, 4)).to(device).eval()
    else:
        model = DSPFDFNet(dim=dim, num_blocks=(1, 2, 2, 2), heads=(1, 2, 4, 4)).to(device).eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"{arch} (dim={dim}) Total Params: {total_params:,} ({total_params / 1e6:.4f}M)")
    for name, mod in [
        ("deg_enc", getattr(model, "deg_enc", None)),
        ("sem_enc", getattr(model, "sem_enc", None)),
        ("rectifier", getattr(model, "rectifier", None)),
        ("stripe_gate", getattr(model, "stripe_gate", None)),
        ("detail_branch", getattr(model, "detail_branch", None)),
        ("base_branch", getattr(model, "base_branch", None)),
    ]:
        if mod is not None:
            p = sum(x.numel() for x in mod.parameters())
            print(f"  {name}: {p:,} ({p / 1e6:.4f}M)")

    class FusionOnlyWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, ir, vi):
            return self.m(ir, vi)["fusion"]

    w_model = FusionOnlyWrapper(model).to(device).eval()

    stats = {}
    macs_g = 0.0
    for (H, W) in [(128, 128), (640, 480)]:
        ir = torch.randn(1, 3, H, W, device=device)
        vi = torch.randn(1, 3, H, W, device=device)
        if (H, W) == (128, 128):
            macs, _ = profile(w_model, inputs=(ir, vi), verbose=False)
            macs_g = macs / 1e9
            print(f"MACs 128x128 (exact thop, zero hidden blackbox): {macs_g:.4f}G")

        with torch.no_grad():
            for _ in range(30):
                _ = model(ir, vi)
            torch.cuda.synchronize()
            ts = []
            for _ in range(100):
                t0 = time.perf_counter()
                out = model(ir, vi)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            base_mem = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            out = model(ir, vi)
            torch.cuda.synchronize()
            peak_mem = torch.cuda.max_memory_allocated()
            lat_ms = sum(ts) / len(ts)
            peak_mb = peak_mem / 1024 / 1024
            stats[f"{H}x{W}"] = (lat_ms, peak_mb)
            print(
                f"Latency {H}x{W}: mean={lat_ms:.2f}ms, FPS={1000.0/lat_ms:.2f}, "
                f"peak_alloc={peak_mb:.1f}MB, act={(peak_mem-base_mem)/1024/1024:.1f}MB, "
                f"F_D_shape={tuple(out['detail_feat'].shape)}"
            )

    model.train()
    ir_t = torch.rand(2, 3, 128, 128, device=device)
    vi_t = torch.rand(2, 3, 128, 128, device=device)
    out = model(ir_t, vi_t, ir_t, vi_t)
    loss = out["fusion"].mean() + out["detail_feat"].mean()
    loss.backward()
    grad_norm = sum(p.grad.norm().item() for p in model.detail_branch.parameters() if p.grad is not None)
    print(f"Gradient check OK! detail_branch grad norm = {grad_norm:.4f}")
    if getattr(model, "stripe_gate", None) is not None:
        sg_norm = sum(p.grad.norm().item() for p in model.stripe_gate.parameters() if p.grad is not None)
        print(f"stripe_gate grad norm = {sg_norm:.4f}")

    if csv_out:
        os.makedirs(os.path.dirname(os.path.abspath(csv_out)), exist_ok=True)
        write_hdr = not os.path.exists(csv_out)
        with open(csv_out, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if write_hdr:
                w.writerow(["RunName", "Arch", "Dim", "Params_M", "MACs_128_G", "Lat128_ms", "VRAM128_MB", "Lat640_ms", "VRAM640_MB"])
            w.writerow([
                run_name or arch,
                arch,
                dim,
                f"{total_params / 1e6:.4f}",
                f"{macs_g:.4f}",
                f"{stats['128x128'][0]:.2f}",
                f"{stats['128x128'][1]:.1f}",
                f"{stats['640x480'][0]:.2f}",
                f"{stats['640x480'][1]:.1f}",
            ])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["dspf_df_v1", "dspf_df_v2", "dspf_df_v4", "dspf_df_v5"], default="dspf_df_v2")
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--no_sfdpm", action="store_true")
    ap.add_argument("--no_rectifier", action="store_true")
    ap.add_argument("--no_dghfi_retinex", action="store_true")
    ap.add_argument("--no_dghfi", action="store_true")
    ap.add_argument("--no_retinex", action="store_true")
    ap.add_argument("--no_dcgf", action="store_true")
    ap.add_argument("--no_deggate", action="store_true")
    ap.add_argument("--no_semmod", action="store_true")
    ap.add_argument("--no_freq_decouple", action="store_true")
    ap.add_argument("--no_stripe", action="store_true")
    ap.add_argument("--csv_out", default="")
    ap.add_argument("--run_name", default="")
    args = ap.parse_args()
    measure(
        arch=args.arch,
        dim=args.dim,
        use_sfdpm=not args.no_sfdpm,
        use_rectifier=not args.no_rectifier,
        use_dghfi_retinex=not args.no_dghfi_retinex,
        use_stripe_gate=not args.no_stripe,
        use_dghfi=(False if args.no_dghfi else None),
        use_retinex=(False if args.no_retinex else None),
        use_dcgf=not args.no_dcgf,
        use_deggate=not args.no_deggate,
        use_semmod=not args.no_semmod,
        use_freq_decouple=not args.no_freq_decouple,
        csv_out=args.csv_out,
        run_name=args.run_name,
    )
