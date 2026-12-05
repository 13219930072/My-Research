import argparse
import os
import shutil
import time
import cv2
import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO

STAGE1_ROOT = "/home/hyhz/HT/HT-Neon-improve/stage1_fusion_2026"
LLVIP_ROOT = "/home/hyhz/HT/test_img/LLVIP_test"
DET_ROOT = os.path.join(STAGE1_ROOT, "detection_eval")
YOLO_WEIGHTS = "/home/hyhz/dual_light_competition/yolo/ultralytics-main/yolo11s.pt"

COCO80_NAMES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane", 5: "bus", 6: "train", 7: "truck",
    8: "boat", 9: "traffic light", 10: "fire hydrant", 11: "stop sign", 12: "parking meter", 13: "bench",
    14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow", 20: "elephant", 21: "bear",
    22: "zebra", 23: "giraffe", 24: "backpack", 25: "umbrella", 26: "handbag", 27: "tie", 28: "suitcase",
    29: "frisbee", 30: "skis", 31: "snowboard", 32: "sports ball", 33: "kite", 34: "baseball bat",
    35: "baseball glove", 36: "skateboard", 37: "surfboard", 38: "tennis racket", 39: "bottle",
    40: "wine glass", 41: "cup", 42: "fork", 43: "knife", 44: "spoon", 45: "bowl", 46: "banana",
    47: "apple", 48: "sandwich", 49: "orange", 50: "broccoli", 51: "carrot", 52: "hot dog", 53: "pizza",
    54: "donut", 55: "cake", 56: "chair", 57: "couch", 58: "potted plant", 59: "bed", 60: "dining table",
    61: "toilet", 62: "tv", 63: "laptop", 64: "mouse", 65: "remote", 66: "keyboard", 67: "cell phone",
    68: "microwave", 69: "oven", 70: "toaster", 71: "sink", 72: "refrigerator", 73: "book", 74: "clock",
    75: "vase", 76: "scissors", 77: "teddy bear", 78: "hair drier", 79: "toothbrush",
}


def resolve_method_dir(dataset_mode, method_name):
    if dataset_mode in ("clean_3463", "sanity_50"):
        fixed = {
            "VI": os.path.join(LLVIP_ROOT, "vi"),
            "IR": os.path.join(LLVIP_ROOT, "ir"),
            "CDDFuse": os.path.join(LLVIP_ROOT, "fused_eval/CDDFuse/fused_images/LLVIP_test"),
            "LAMF": os.path.join(LLVIP_ROOT, "fused_eval/LAMF/fused_images/LLVIP_test"),
        }
        if method_name in fixed:
            return fixed[method_name]
        return os.path.join(DET_ROOT, "clean_fused", method_name)
    return os.path.join(DET_ROOT, "llvip_degraded_500", method_name)


def index_images(img_dir):
    return {
        os.path.splitext(f)[0]: os.path.join(img_dir, f)
        for f in sorted(os.listdir(img_dir))
        if os.path.splitext(f)[1].lower() in (".jpg", ".jpeg", ".png")
    }


def prepare_yolo_eval_dir(tag, stems, img_dir, label_dir):
    ws = os.path.join(DET_ROOT, "yolo_tmp", tag)
    if os.path.exists(ws):
        shutil.rmtree(ws)
    im_out = os.path.join(ws, "images")
    lb_out = os.path.join(ws, "labels")
    os.makedirs(im_out, exist_ok=True)
    os.makedirs(lb_out, exist_ok=True)

    img_map = index_images(img_dir)
    for stem in stems:
        src_im = img_map[stem]
        ext = os.path.splitext(src_im)[1]
        os.symlink(src_im, os.path.join(im_out, f"{stem}{ext}"))
        src_lb = os.path.join(label_dir, f"{stem}.txt")
        os.symlink(src_lb, os.path.join(lb_out, f"{stem}.txt"))

    yaml_path = os.path.join(ws, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump({
            "path": ws,
            "train": "images",
            "val": "images",
            "nc": 80,
            "names": COCO80_NAMES,
        }, f, sort_keys=False)
    return ws, yaml_path


def make_detection_visuals(stems, label_dir, model, vis_dir):
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs(vis_dir + "_jpg", exist_ok=True)
    picks = stems[:4]
    methods = ["VI_deg", "IR_deg", "DSPFusion_v1.0_official", "full_50k_dspf_df_d32"]
    sc_names = ["S0_LowLight", "S1_Glare_Noise", "S2_HazeRain", "S3_DarkBlur_Stripe"]

    for i, stem in enumerate(picks):
        panels = []
        gt_boxes = []
        with open(os.path.join(label_dir, f"{stem}.txt"), "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    _, cx, cy, bw, bh = map(float, parts)
                    gt_boxes.append((cx, cy, bw, bh))

        for m in methods:
            img_path = index_images(resolve_method_dir("degraded_500", m))[stem]
            im = cv2.imread(img_path)
            h, w = im.shape[:2]
            for cx, cy, bw, bh in gt_boxes:
                x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
                x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
                cv2.rectangle(im, (x1, y1), (x2, y2), (0, 220, 255), 2)
            res = model.predict(im, classes=[0], conf=0.35, imgsz=640, device=0, verbose=False)[0]
            if res.boxes is not None:
                for b in res.boxes.xyxy.cpu().numpy():
                    x1, y1, x2, y2 = map(int, b[:4])
                    cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(im, m, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
            panels.append(im)

        strip = np.concatenate(panels, axis=1)
        out_png = os.path.join(vis_dir, f"{sc_names[i]}_{stem}.png")
        cv2.imwrite(out_png, strip)
        sh, sw = strip.shape[:2]
        nh = int(sh * 1500 / sw)
        out_jpg = os.path.join(vis_dir + "_jpg", f"{sc_names[i]}_{stem}.jpg")
        cv2.imwrite(out_jpg, cv2.resize(strip, (1500, nh), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"Saved 4 annotated detection strips to {vis_dir}_jpg", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["sanity_50", "clean_3463", "degraded_500"], required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--vis_dir", default="")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    label_dir = os.path.join(DET_ROOT, "llvip_yolo_labels")
    all_stems = sorted([os.path.splitext(f)[0] for f in os.listdir(LLVIP_ROOT + "/ir") if f.lower().endswith((".jpg", ".png"))])
    if args.dataset == "sanity_50":
        stems = all_stems[:50]
    elif args.dataset == "clean_3463":
        stems = all_stems
    else:
        stems = all_stems[::6][:500]

    model = YOLO(YOLO_WEIGHTS)
    rows = []
    for m in args.methods:
        t0 = time.time()
        img_dir = resolve_method_dir(args.dataset, m)
        ws, yaml_path = prepare_yolo_eval_dir(f"{args.dataset}_{m}", stems, img_dir, label_dir)
        res = model.val(
            data=yaml_path, split="val", classes=[0], imgsz=args.imgsz,
            batch=args.batch, device=0, workers=4, verbose=False, plots=False,
        )
        rows.append({
            "Method": m,
            "Dataset": args.dataset,
            "N": len(stems),
            "Precision": float(res.box.mp),
            "Recall": float(res.box.mr),
            "mAP50": float(res.box.map50),
            "mAP50_95": float(res.box.map),
            "Eval_s": time.time() - t0,
        })
        print(
            f"[{args.dataset}] {m:26s} | N={len(stems)} | P={res.box.mp:.4f} R={res.box.mr:.4f} "
            f"mAP50={res.box.map50:.4f} mAP50-95={res.box.map:.4f}",
            flush=True,
        )
        shutil.rmtree(ws, ignore_errors=True)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"Saved detection summary to {args.out_csv}", flush=True)
    if args.vis_dir and args.dataset == "degraded_500":
        make_detection_visuals(stems, label_dir, model, args.vis_dir)


if __name__ == "__main__":
    main()
