import argparse
import os
import shutil
import time
import pandas as pd
from ultralytics import YOLO

from run_yolo11_llvip import LLVIP_ROOT, DET_ROOT, STAGE1_ROOT, YOLO_WEIGHTS, prepare_yolo_eval_dir, resolve_method_dir

SCENARIOS = [
    (0, "S0_LowLight_VI"),
    (1, "S1_Glare_Noise"),
    (2, "S2_HazeRain_VI"),
    (3, "S3_DarkBlur_Stripe"),
]
DEFAULT_METHODS = [
    "VI_deg",
    "IR_deg",
    "DSPFusion_v1.0_official",
    "full_50k_dspf_df_d32",
    "full_50k_no_sfdpm",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    ap.add_argument("--out_csv", default=os.path.join(STAGE1_ROOT, "results/p1_llvip_deg500_by_scenario.csv"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    label_dir = os.path.join(DET_ROOT, "llvip_yolo_labels")
    all_stems = sorted([
        os.path.splitext(f)[0]
        for f in os.listdir(os.path.join(LLVIP_ROOT, "ir"))
        if f.lower().endswith((".jpg", ".png"))
    ])[::6][:500]
    assert len(all_stems) == 500, f"Expected 500 degraded LLVIP stems, got {len(all_stems)}"

    model = YOLO(YOLO_WEIGHTS)
    rows = []
    for m in args.methods:
        img_dir = resolve_method_dir("degraded_500", m)
        for sc_id, sc_name in SCENARIOS + [(-1, "ALL_500")]:
            stems = all_stems if sc_id < 0 else [s for idx, s in enumerate(all_stems) if idx % 4 == sc_id]
            t0 = time.time()
            ws, yaml_path = prepare_yolo_eval_dir(f"p1_{sc_name}_{m}", stems, img_dir, label_dir)
            res = model.val(
                data=yaml_path, split="val", classes=[0], imgsz=args.imgsz,
                batch=args.batch, device=0, workers=4, verbose=False, plots=False,
            )
            rows.append({
                "Method": m,
                "Scenario": sc_name,
                "N": len(stems),
                "Precision": float(res.box.mp),
                "Recall": float(res.box.mr),
                "mAP50": float(res.box.map50),
                "mAP50_95": float(res.box.map),
                "Eval_s": time.time() - t0,
            })
            print(
                f"[{sc_name:18s}] {m:24s} | N={len(stems):3d} | P={res.box.mp:.4f} R={res.box.mr:.4f} "
                f"mAP50={res.box.map50:.4f} mAP50-95={res.box.map:.4f}",
                flush=True,
            )
            shutil.rmtree(ws, ignore_errors=True)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"Saved LLVIP-Deg scenario breakdown to {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
