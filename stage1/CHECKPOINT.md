# Stage-1 & Downstream Detection Complete Checkpoint (`hyhz-research` / `stage1_fusion_2026`)

- **Updated**: `2026-12-04 20:10 CST`
- **Status**: **PHASE A–D + P0 + P1 + STAGE-1 ZERO-TRAINING CLOSURE 100% COMPLETE** — Phase-A..D, P0, P1 (`S0-S3`, `FMB-OOD`, `RealNight`, Paired Significance, `A5a/A5b/A8`, Clean `LLVIP-3463`, Mechanism Heatmaps), AND **Stage-1 Closure (`p1_deg_confusion.csv`, `p1_prior_rectifier_eval.csv`, Controlled Multi-Res Efficiency Benchmark, Refreshed Unclipped Heatmaps, Clean 4-Dataset Zoom Strips & Ablation Zoom Strips)** are complete and synced.
- **Latest Quota Snapshot (`20:09 CST`)**: active `gemini-weekly = 47.20%` (`>= 40%`), `gemini-5h = 56.77%` (`>= 50%`).
- **Asset Protection Verified**: `/home/hyhz/HT/test_img/*` (including `FMB` & `LLVIP_test`), `MY-CDDFuse`, `黄涛-开题报告_V2.docx`, `GLOBAL_BASELINE_MEMORY.md` unmodified.

---

## 1. Phase-A Gate & Phase-B Full 50k Single-GPU Summary (`dspf_df_v4`)

- **Gate Outcome**: `gate_v5` (`AnisotropicStripeGate` 5,480 params + `L_stripe`) hurt clean `TNO SSIM` (`1.2939 -> 1.1806`) / `FMB MI` (`3.6747 -> 3.2039`) / `FMB-Deg Qabf` (`0.5004 -> 0.4741`), so `dspf_df_v4` was locked; 50k convergence naturally suppressed upper-frame `S3` stripes cleanly (`results/visuals_full50k/S3_DarkBlur_Stripe_00046.jpg`).
- **Efficiency (`results/profile_full50k.txt`, TF32 off)**: `4.9931M` Params (`-64.4%` vs DSPFusion `14.0122M`), `8.6423G` MACs (`128×128`), `128×128: 27.92ms / 100.8MB`, `640×480: 154.37ms / 1412.3MB` (`-31.4%` vs DSPF, `-41.6%` vs LAMF).
- **Stage-2 `F_D` Bridge Verified (`gen_llvip_fused.py --mode bridge_check`)**:
  - Inference (`1280×1024`, LLVIP): **`F_D = (1, 64, 1024, 1280)`**, finite `std = 0.0550`.
  - Joint Fine-Tuning Check (`640×640`, AMP fp16): **`F_D = (1, 64, 640, 640)`**, `detail_branch grad = 1.4511`, `peak_vram = 10993.4 MB` (fits cleanly in 24GB RTX 3090; FP32 `640×640` full backprop exceeds 24GB without AMP/checkpointing, consistent with Thesis §1.2.3).
- **Clean 655 (`results/full_50k_dspf_df_d32_655.csv`)**: `ALL(655)`: `EN=6.9163, SD=39.5002, SF=14.5624, MI=3.2001, SCD=1.4632, VIF=0.9371 (#1), Qabf=0.6859 (#1), SSIM=1.3927 (uni 0.6963), AG=4.7907, NABF=0.2986 (-49.2% vs DSPFusion_v1.0_official 0.5877)`.
- **`FMB-Degraded (280, seed=2026)` (`results/FMB_degraded_stress_full50k_280.csv`)**:
  - `DSPFusion_v1.0_official`: `EN=6.7002, SD=40.4104, SF=11.3384, MI=1.7010, SCD=1.0049, VIF=0.6570, Qabf=0.4416, SSIM=1.2020 (0.6010), AG=3.6107, NABF=0.3103, Time=0.2687s`
  - `fast_baseline_aligned` *(loads balanced 5k checkpoint `fast_v4_baseline_bal_final.pth`)*: `MI=1.7073, VIF=0.5561, Qabf=0.4337, SSIM=1.3108 (0.6554), NABF=0.3509, Time=0.2674s`
  - **`full_50k_dspf_df_d32`**: `EN=6.7721, SD=37.4924, SF=11.2301, MI=1.8863 (#1), SCD=1.2352, VIF=0.6604 (#1), Qabf=0.5114 (#1), SSIM=1.3529 (0.6764, #1), AG=3.6235, NABF=0.3027 (#1), Time=0.2322s (#1)`

---

## 2. Phase-C Strictly Iso-Budget 15k Single-GPU Ablations (`p160, bs=8, d32, seed=42`)

- `abl_full_15k` (`med_v4s`): Clean `ALL(655): EN=6.8945, SD=40.0192, SF=14.4115, MI=3.2987, SCD=1.4732, VIF=0.9001, Qabf=0.6635, SSIM=1.3980 (0.6990), AG=4.6783, NABF=0.3565`; `FMB-Deg(280): EN=6.8914, SD=38.2217, SF=11.6081, MI=1.7918, SCD=1.3579, VIF=0.6206, Qabf=0.5004, SSIM=1.3289 (0.6644), AG=3.7949, NABF=0.3313, Time=0.2316s`.
- `abl_A1_no_deg`: Clean `VIF=0.9536, Qabf=0.7119, SD=36.2933`; **`FMB-Deg Qabf=0.4002 (-20.0%), SSIM=1.1351 (-14.6%), SCD=1.0129, VIF=0.5916`**.
- `abl_A2_no_sfdpm`: `ALL(655) NABF=0.4148 (+16.3%), SD=38.4974`; `FMB-Deg SCD=1.2645, Qabf=0.4984` (`4.6070M` Params, `8.0204G` MACs, `640×480: 142.62ms / 1407.1MB`).
- `abl_A3_no_rect`: `ALL(655) NABF=0.4231 (+18.7%), SD=37.9531, VIF=0.8938, Qabf=0.6585`; `FMB-Deg VIF=0.6088, Qabf=0.4960` (`4.8184M` Params, `8.6395G` MACs).
- `abl_A4_no_dghfi` *(bundled `--no_dg`, historical 15k)*: `ALL(655) VIF=0.8781, Qabf=0.6526, SF=13.9674`; **`FMB-Deg Qabf=0.4632 (-7.4%), SF=10.7994, VIF=0.5928`** (`4.9802M` Params, `8.4997G` MACs, `640×480 VRAM 1424.5 MB`).

---

## 3. Phase-D Downstream Object Detection (`YOLO11s`, `classes=[0] person`, `imgsz=640`, GPU 0)

### A. Clean `LLVIP_test` Full Benchmark (`N = 3,463`, `8,302` person instances, `results/LLVIP_3463_detection_summary.csv`)

| Method | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| `VI` (Visible only) | 0.8901 | 0.7141 | 0.7958 | 0.4448 |
| `IR` (Thermal only) | 0.8975 | 0.6822 | 0.8036 | 0.5271 |
| `CDDFuse` (pre-existing) | **0.9125** | 0.7098 | 0.8118 | 0.5292 |
| `LAMF` (pre-existing) | 0.9076 | **0.7215** | **0.8186** | **0.5339** |
| `DSPFusion_v1.0_official` | 0.8972 | 0.7156 | 0.8089 | 0.5230 |
| **`full_50k_dspf_df_d32` (50k)** | 0.8866 | 0.7114 | **0.8108** | **0.5284** |
| **`full_50k_no_sfdpm` (50k, P0-2)** | 0.8742 | 0.7014 | 0.8027 | 0.5241 |
| `abl_full_15k` | 0.8892 | 0.6801 | 0.7929 | 0.5170 |
| `abl_A1_no_deg` | 0.8768 | 0.6922 | 0.7931 | 0.5181 |
| `abl_A2_no_sfdpm` | 0.8775 | 0.6997 | 0.8007 | 0.5199 |
| `abl_A3_no_rect` | 0.8852 | 0.6909 | 0.7982 | 0.5218 |
| `abl_A4_no_dghfi` *(bundled)* | 0.8785 | 0.6862 | 0.7909 | 0.5165 |

### B. `LLVIP-Degraded` Benchmark (`N = 500`, `1,224` instances, `seed=2026`, `results/LLVIP_degraded_500_detection_summary.csv`)

| Method | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| `VI_deg` | 0.8421 | 0.5446 | 0.6158 | 0.3239 |
| `IR_deg` | 0.8878 | 0.5907 | 0.7229 | 0.4566 |
| `DSPFusion_v1.0_official` | **0.9044** | 0.6804 | **0.7936** | **0.5081** |
| `DSPFusion_official_no_minmax` *(P0-1)* | **0.9050** | **0.6822** | 0.7928 | **0.5081** |
| **`full_50k_dspf_df_d32` (50k)** | 0.8806 | 0.6789 | 0.7741 | 0.4936 |
| `full_50k_plus_minmax` *(P0-1)* | 0.8806 | 0.6789 | 0.7742 | 0.4936 |
| `full_50k_no_sfdpm` *(50k, P0-2)* | 0.8807 | 0.6754 | 0.7756 | 0.4955 |
| `abl_full_15k` | 0.8735 | 0.6577 | 0.7672 | 0.4918 |
| `abl_A1_no_deg` | 0.8692 | 0.6307 | 0.7441 | 0.4742 |
| `abl_A2_no_sfdpm` | 0.8813 | 0.6658 | 0.7733 | 0.4930 |
| `abl_A3_no_rect` | 0.8794 | 0.6487 | 0.7676 | 0.4909 |
| `abl_A4_no_dghfi` *(bundled)* | 0.8667 | 0.6533 | 0.7627 | 0.4887 |
| `abl_A4a_no_dghfi` *(single-var, P0-3)* | **0.8872** | 0.6489 | 0.7674 | 0.4924 |
| `abl_A4b_no_retinex` *(single-var, P0-3)* | 0.8771 | **0.6178** | **0.7371** | **0.4743** |
| `abl_A5_no_dcgf` *(single-var, P0-3)* | 0.8738 | 0.6708 | 0.7745 | 0.4935 |
| `abl_A6_no_freqloss` *(single-var, P0-3)* | 0.8838 | 0.6593 | 0.7756 | 0.4951 |
| `abl_A7_orig_loss` *(arch vs loss, P0-3)* | 0.8775 | **0.6822** | **0.7867** | **0.4974** |

---

## 4. P0 Scientific Rigor & Single-Variable Decoupling Resolution (`2026-12-02`)

### P0-1: 2×2 `min-max` Post-Processing Decoupling (`eval_p0_minmax.py`)

| Configuration | `ALL(655)` EN / SD / MI / VIF / Qabf / SSIM / NABF | `LLVIP-Deg (500)` P / R / mAP50 / mAP50-95 |
|---|---|---|
| `DSPFusion_v1.0_official` (w/ `min-max`) | `6.9095 / 39.6874 / 2.9298 / 0.8985 / 0.6489 / 1.3635 / 0.5877` | `0.9044 / 0.6804 / 0.7936 / 0.5081` |
| `DSPFusion_official_no_minmax` | `6.8963 / 39.3403 / 2.9263 / 0.8950 / 0.6501 / 1.3652 / 0.5489` | `0.9050 / 0.6822 / 0.7928 / 0.5081` |
| `full_50k_dspf_df_d32` (native `[0,1]`) | `6.9163 / 39.5002 / 3.2001 / 0.9371 / 0.6859 / 1.3927 / 0.2986` | `0.8806 / 0.6789 / 0.7741 / 0.4936` |
| `full_50k_plus_minmax` | `6.9286 / 39.8299 / 3.1855 / 0.9394 / 0.6847 / 1.3911 / 0.3492` | `0.8806 / 0.6789 / 0.7742 / 0.4936` |

- **Finding**: Post-hoc `min-max` normalization has near-zero effect on zero-shot `LLVIP-Deg (500)` detection (`±0.0008 mAP50`), while systematically inflating clean `ALL(655)` artifact noise `NABF` (`full_50k: 0.298563 -> 0.349215`, `+17.0%` / `+16.9%` at 4dp; `DSPFusion: 0.5489 -> 0.5877`). Both `min-max` removal in `DSPF-DF` and `full_50k` clean fusion superiority are cleanly decoupled.

### P0-2: 50k `SFDPM` Full-Convergence Verification (`full_50k_no_sfdpm`, GPU 0)

| Model (50k steps) | Params / MACs / 640×480 | `ALL(655)` MI / SCD / VIF / Qabf / SSIM / NABF | `FMB-Deg(280)` MI / SCD / VIF / Qabf / SSIM / NABF | `LLVIP-3463` mAP50 / 50-95 | `LLVIP-Deg` mAP50 / 50-95 |
|---|---|---|---|---|---|
| **`full_50k_dspf_df_d32` (w/ SFDPM)** | `4.9931M / 8.6423G / 154.37ms / 1412.3MB` | `3.2001 / 1.4632 / 0.9371 / 0.6859 / 1.3927 / 0.2986` | `1.8863 / 1.2352 / 0.6604 / 0.5114 / 1.3529 / 0.3027` | **`0.8108 / 0.5284`** | `0.7741 / 0.4936` |
| `full_50k_no_sfdpm` (w/o SFDPM) | `4.6070M / 8.0204G / 142.62ms / 1407.1MB` | `3.0605 / 1.4763 / 0.9396 / 0.6734 / 1.3821 / 0.4062` | `1.8649 / 1.3106 / 0.6831 / 0.5238 / 1.3531 / 0.3407` | `0.8027 / 0.5241` | `0.7756 / 0.4955` |

- **Finding**: Overturns the 15k under-convergence ambiguity: at 50k convergence, `SFDPM` is decisive on **clean fusion quality** (`MI +4.6%`, `Qabf +1.9%`, `SSIM 1.3927 vs 1.3821`, **`NABF -26.5%`**: `0.2986 vs 0.4062`), **`FMB-Degraded` artifact control** (`NABF -11.2%`: `0.3027 vs 0.3407`), and **clean `LLVIP 3,463` detection** (`mAP50 0.8108 vs 0.8027`). Without `SFDPM`, the model over-enhances noisy contrast (`SD=40.64`) with `+36.0%` higher clean artifacts (`NABF=0.4062`), trading clean-domain fidelity for a tiny `FMB-Deg Qabf` / `LLVIP-Deg mAP50 (+0.0015)` edge.

### P0-3: Single-Variable 15k Ablations & Arch-vs-Loss Attribution (`ablation_profiles.csv` + `ALL 655` + `FMB-Deg 280` + `LLVIP-Deg 500`)

| Variant (15k, `p160, bs=8, d32, seed=42`) | Params / MACs / 640×480 | `ALL(655)` EN / SD / SF / MI / SCD / VIF / Qabf / SSIM / AG / NABF | `FMB-Deg(280)` EN / SD / SF / MI / SCD / VIF / Qabf / SSIM / AG / NABF | `LLVIP-Deg(500)` P / R / mAP50 / 50-95 |
|---|---|---|---|---|
| `abl_full_15k` (Full V4 ref) | `4.9931M / 8.6423G / 154.37ms / 1412.3MB` | `6.8945 / 40.0192 / 14.4115 / 3.2987 / 1.4732 / 0.9001 / 0.6635 / 1.3980 / 4.6783 / 0.3565` | `6.8914 / 38.2217 / 11.6081 / 1.7918 / 1.3579 / 0.6206 / 0.5004 / 1.3289 / 3.7949 / 0.3313` | `0.8735 / 0.6577 / 0.7672 / 0.4918` |
| `abl_A4a_no_dghfi` (no DG-HFI only) | `4.9808M / 8.5091G / 150.75ms / 1425.5MB` | `6.9269 / 39.6696 / 14.8341 / 2.9999 / 1.4421 / 0.9013 / 0.6566 / 1.3889 / 4.8368 / 0.4709` | `6.8806 / 36.8662 / 11.9568 / 1.7895 / 1.3104 / 0.6275 / 0.5075 / 1.3356 / 3.9332 / 0.3760` | `0.8872 / 0.6489 / 0.7674 / 0.4924` |
| `abl_A4b_no_retinex` (no Retinex only) | `4.9925M / 8.6329G / 153.57ms / 1410.8MB` | `6.8937 / 39.3144 / 15.0071 / 3.5525 / 1.3398 / 0.9319 / 0.6642 / 1.3850 / 4.7900 / 0.3891` | `6.8543 / 36.6853 / 12.4717 / 1.8218 / 1.2763 / 0.6370 / 0.5217 / 1.3428 / 3.9366 / 0.3509` | `0.8771 / 0.6178 / 0.7371 / 0.4743` |
| `abl_A5_no_dcgf` (PlainConcat fuse) | `4.5644M / 8.4188G / 148.91ms / 1409.6MB` | `6.8649 / 38.1714 / 14.5857 / 3.3387 / 1.4003 / 0.9228 / 0.6781 / 1.3965 / 4.7658 / 0.3974` | `6.8111 / 36.4848 / 11.3861 / 1.8242 / 1.2188 / 0.6440 / 0.5067 / 1.3403 / 3.7019 / 0.3201` | `0.8738 / 0.6708 / 0.7745 / 0.4935` |
| `abl_A6_no_freqloss` (`L_freq=0`) | `4.9931M / 8.6423G / 154.02ms / 1412.3MB` | `6.8339 / 37.7880 / 14.3096 / 3.6012 / 1.3778 / 0.9099 / 0.6766 / 1.3967 / 4.6477 / 0.2789` | `6.7657 / 35.3676 / 10.9773 / 1.8672 / 1.2297 / 0.6039 / 0.4760 / 1.3272 / 3.6225 / 0.3087` | `0.8838 / 0.6593 / 0.7756 / 0.4951` |
| `abl_A7_orig_loss` (official DSPF loss) | `4.9931M / 8.6423G / 153.66ms / 1412.3MB` | `6.7582 / 35.9807 / 13.7570 / 3.4275 / 1.3590 / 0.8631 / 0.6450 / 1.4200 / 4.4244 / 0.2565` | `6.6530 / 32.5858 / 10.3841 / 1.8572 / 1.1482 / 0.5993 / 0.4683 / 1.3743 / 3.2868 / 0.2297` | `0.8775 / 0.6822 / 0.7867 / 0.4974` |

- **Decoupling Conclusions**:
  1. **`Retinex` (`A4b`) drives degraded detection & structural correlation**: Removing Retinex collapses `LLVIP-Deg 500` **`mAP50` `0.7672 -> 0.7371` (`-3.01%`)**, Recall **`0.6577 -> 0.6178` (`-3.99%`)**, and clean `ALL(655) SCD` (`1.4732 -> 1.3398`).
  2. **`DG-HFI v4` (`A4a`) controls artifacts & mutual fidelity**: Removing `DG-HFI v4` spikes clean `NABF` **`0.3565 -> 0.4709` (`+32.1%`)** and `FMB-Deg NABF` (`0.3313 -> 0.3760`), and drops clean `MI` (`3.2987 -> 2.9999`) & `Qabf` (`0.6635 -> 0.6566`).
  3. **`DCGF` (`A5`) drives global contrast, SCD & artifact control**: Removing `DCGF` drops clean `SD` (`40.0192 -> 38.1714`), `SCD` (`1.4732 -> 1.4003`), `FMB-Deg SCD` (`1.3579 -> 1.2188`), and raises clean `NABF` (`0.3565 -> 0.3974`).
  4. **`FreqLoss` (`A6`) preserves degraded detail & clean contrast**: Removing `FreqLoss` drops `FMB-Deg Qabf` (`0.5004 -> 0.4760`), `SF` (`11.6081 -> 10.9773`), clean `SD` (`40.0192 -> 37.7880`), and `SCD` (`1.4732 -> 1.3778`).
  5. **`Arch vs Loss` (`A7_orig_loss`) resolves the zero-shot detection paradox**: Official `DSPFusion` loss on `DSPF-DF` arch severely degrades fusion contrast/sharpness (`ALL(655): VIF 0.9001->0.8631, Qabf 0.6635->0.6450, SD 40.0192->35.9807, SF 14.4115->13.7570`; `FMB-Deg: Qabf 0.5004->0.4683, SD 38.2217->32.5858`), proving `DSPFDFLossV4` delivers the fusion gain; **simultaneously**, `A7`'s high thermal-pixel `SSIM` (`1.3743`) & ultra-low `NABF` (`0.2297`) raise zero-shot COCO-YOLO `LLVIP-Deg 500` to **`0.7867`** (nearly matching `DSPFusion_v1.0_official` `0.7936`), proving why a COCO-pretrained detector prefers low-contrast IR-like outputs and directly motivating Stage-2 `F_D` task-driven joint fine-tuning.
  6. **Honest Scope Note**: At 15k without Stage-2 fine-tuning, removing `DCGF` (`A5`) or `FreqLoss` (`A6`) alone did not hurt zero-shot `LLVIP-Deg 500` (`0.7745 / 0.7756` vs `0.7672`); their validated role is Stage-1 fusion fidelity/contrast/artifact control rather than zero-shot detector preference.

---

## 5. P1 Stage-1 Rigor, OOD, Scenario Splits, Freq-Decouple Ablation & Mechanism Visuals (`2026-12-03`)

### Item 2A: Per-Scenario Degradation Breakdown (`FMB-Deg 280` & `LLVIP-Deg 500`, 70 / 125 per scenario)

- **`FMB-Deg (280)` (`results/p1_fmb_deg_by_scenario.csv`, `Qabf / SSIM / MI / SCD / NABF`)**:
  - `S0_LowLight_VI` (`70`): `full_50k` = **`0.5369 / 1.3790 / 2.1281 / 1.5607 / 0.4970`** vs `DSPF_official` = `0.2918 / 0.9467 / 2.0396 / 1.1324 / 0.1506` (`Qabf +84.0%`, `SSIM +45.7%`).
  - `S1_Glare_Noise` (`70`): `full_50k` = **`0.5938 / 1.2910 / 1.5776 / 0.6208 / 0.3218`** vs `DSPF_official` = `0.5771 / 1.2883 / 1.5339 / 0.5491 / 0.4511` (`NABF -28.7%`).
  - `S2_HazeRain_VI` (`70`): `full_50k` = `0.5076 / 1.3570 / 1.7385 / 1.2488 / 0.1920` vs `DSPF_official` = **`0.6070`** `/ 1.3431 / 1.2717 / 0.8387 / 0.4009` (`DSPF` stretches haze contrast at `+109%` higher `NABF`, while `full_50k` leads `MI/SCD/SSIM/NABF`).
  - `S3_DarkBlur_Stripe` (`70`): `full_50k` = **`0.4072 / 1.3845 / 2.1010 / 1.5103 / 0.1999`** vs `DSPF_official` = `0.2905 / 1.2301 / 1.9587 / 1.4993 / 0.2386` (`Qabf +40.2%`, `NABF -16.2%`).
- **`LLVIP-Deg (500)` Zero-Shot Detection by Scenario (`results/p1_llvip_deg500_by_scenario.csv`)**:
  - `S0_LowLight_VI` (`125`): **`full_50k` = `P=0.9116, R=0.6514, mAP50=0.7634, 50-95=0.4990`** > `DSPF_official` (`0.8235 / 0.6383 / 0.7491 / 0.4999`) > `VI_deg` (`0.2835 mAP50`).
  - `S1_Glare_Noise` (`125`): `DSPF_official` = `0.8985 / 0.7840 / 0.8447 / 0.5408` vs `full_50k` = `0.8957 / 0.7377 / 0.8189 / 0.5290` (`full_50k_no_sfdpm = 0.8197`).
  - `S2_HazeRain_VI` (`125`): `DSPF_official` = `0.9276 / 0.6681 / 0.7917 / 0.5172` vs `full_50k` = `0.8477 / 0.6779 / 0.7731 / 0.4971`.
  - `S3_DarkBlur_Stripe` (`125`): `DSPF_official` = `0.8964 / 0.6656 / 0.7859 / 0.4823` vs `full_50k` = `0.8727 / 0.6454 / 0.7442 / 0.4590`.

### Item 2B: Unseen OOD (`FMB-OOD 280`), Real Natural Night (`N=70/500`), & Paired Significance Tests

| Benchmark / Subset | Method | EN / SD / SF / MI / SCD / VIF / Qabf / SSIM / NABF |
|---|---|---|
| `FMB-OOD (280, seed=2027)` (`results/p1_fmb_ood_280.csv`) | `DSPFusion_v1.0_official` | `6.8917 / 40.6739 / 8.3160 / 1.8642 / 0.8435 / 0.3928 / 0.2416 / 1.2101 / 0.2452` |
| `FMB-OOD (280, seed=2027)` | `fast_baseline_aligned` | `7.0528 / 43.7273 / 10.9967 / 1.4581 / 1.3125 / 0.3024 / 0.2124 / 1.0049 / 0.3584` |
| `FMB-OOD (280, seed=2027)` | **`full_50k_dspf_df_d32`** | `6.4885 / 31.7541 / 7.1236 / 1.5809 / 1.0289 / 0.3689 / 0.1891 / 1.1947 / 0.2127 (#1 low)` |
| `FMB-OOD (280, seed=2027)` | `full_50k_no_sfdpm` | `6.5619 / 33.4203 / 7.5844 / 1.5612 / 1.0871 / 0.3869 / 0.1940 / 1.1660 / 0.2376` |
| `FMB-RealNight (N=70, mean<=0.3929)` (`results/p1_real_night_eval.csv`) | `DSPFusion_v1.0_official` | `6.5486 / 34.6313 / 13.6359 / 2.9908 / 1.1422 / 0.9390 / 0.6405 / 1.5502 / 0.5179` |
| `FMB-RealNight (N=70, mean<=0.3929)` | **`full_50k_dspf_df_d32`** | `6.8533 / 42.0455 / 13.1827 / 2.6803 / 1.4821 / 1.0187 / 0.6595 / 1.5680 / 0.4171` |
| `LLVIP-RealNight-500` (`results/p1_real_night_eval.csv`) | `CDDFuse` / `LAMF` | `MI 3.2105 / 2.8482 | VIF 0.8853 / 0.8554 | Qabf 0.6289 / 0.6399 | NABF 0.1629 / 0.2401` |
| `LLVIP-RealNight-500` | `DSPFusion_v1.0_official` | `7.5085 / 51.1458 / 15.8384 / 2.2192 / 1.3697 / 0.9876 / 0.5472 / 0.9968 / 0.6238` |
| `LLVIP-RealNight-500` | **`full_50k_dspf_df_d32`** | `7.4193 / 49.0497 / 15.0717 / 3.2639 (#1) / 1.3933 / 1.0396 (#1) / 0.7280 (#1) / 1.3107 / 0.3045` |

- **OOD Per-Scenario Detail**: `full_50k` beats `DSPFusion_official` on **`OOD0_MotionBlur_VI`** (`VIF 0.5050 vs 0.3576, Qabf 0.2459 vs 0.2271, SSIM 1.2831 vs 1.2590`), **`OOD1_ExtremeDark_HighNoise`** (`Qabf 0.1867 vs 0.1666, SCD 1.2107 vs 0.8947`), and **`OOD3_MotionDark_PeriodicStripe`** (`VIF 0.2956 vs 0.2847, SSIM 1.1545 vs 1.0516, MI 1.5212 vs 1.4315, NABF 0.2289 vs 0.2505`), while conservatively smoothing heavy JPEG+dense fog in **`OOD2_JPEG_DenseFog_LowIR`** (`Qabf 0.1614 vs 0.4040, NABF 0.0892 vs 0.3718`).
- **Paired Significance (`results/p1_paired_significance.csv`)**: `full_50k` vs `DSPFusion` on `Clean ALL(655)` (`MI p=9.45e-12, SCD p=2.99e-51, VIF p=4.85e-15, Qabf p=1.45e-78, SSIM p=1.49e-27, NABF p=6.52e-128`) and on `FMB_Deg_280` (`MI p=4.33e-15, SCD p=7.83e-24, Qabf p=1.11e-14, SSIM p=3.88e-23`); `full_50k` vs `full_50k_no_sfdpm` on `Clean_ALL_655` (`MI p=1.30e-39, Qabf p=7.08e-82, SSIM p=1.26e-56, NABF p=1.47e-125`).

### Item 3.1: `DCGF` Single-Variable Split (`A5a/A5b`), Freq-Decouple Ablation (`A8`), & Clean `LLVIP-3463` Backfill

| Variant (15k, `p160, bs=8, d32, seed=42`) | Params / MACs / 640×480 | `ALL(655)` SD / MI / SCD / VIF / Qabf / NABF | `FMB-Deg(280)` SD / SCD / VIF / Qabf / NABF | `LLVIP-3463` mAP50 / 50-95 | `LLVIP-Deg(500)` mAP50 / 50-95 |
|---|---|---|---|---|---|
| `abl_full_15k` (ref) | `4.9931M / 8.6423G / 153.98ms` | `40.02 / 3.2987 / 1.4732 / 0.9001 / 0.6635 / 0.3565` | `38.22 / 1.3579 / 0.6206 / 0.5004 / 0.3313` | `0.7929 / 0.5170` | `0.7672 / 0.4918` |
| `abl_A5a_no_deggate` (DegGate off only) | `4.7753M / 8.4860G / 149.60ms` | `36.68 / 3.5042 / 1.2864 / 0.9293 / 0.6884 / 0.2967` | `34.97 / 1.1538 / 0.6327 / 0.4987 / 0.2946` | `0.7860 / 0.5090` | `0.7634 / 0.4896` |
| `abl_A5b_no_semmod` (SemMod off only) | `4.8692M / 8.6422G / 153.10ms` | `38.88 / 3.3145 / 1.3997 / 0.9177 / 0.6719 / 0.4239` | `39.43 / 1.2632 / 0.6307 / 0.5133 / 0.3190` | `0.7902 / 0.5172` | `0.7674 / 0.4941` |
| `abl_A8_no_freq_decouple` (**param-matched**) | **`4.9931M / 8.6423G / 153.05ms`** | `37.94 / 3.1817 / 1.4171 / 0.8882 / 0.6671 / 0.3059` | `34.23 / 1.3349 / 0.6185 / 0.5007 / 0.3386` | `0.7895 / 0.5123` | **`0.7576 / 0.4851`** |

- **Backfilled `LLVIP-3463` (`results/p1_ablations_llvip_3463.csv`)**: `A4a=0.7905/0.5133`, `A4b=0.7868/0.5128`, `A5=0.8048/0.5276`, `A6=0.8040/0.5244`, `A7=0.8077/0.5283`, `A5a=0.7860/0.5090`, `A5b=0.7902/0.5172`, `A8=0.7895/0.5123`.
- **Attribution Findings**: (1) `DegGate` (`A5a`) specifically drives global contrast (`SD`), structural correlation (`SCD -15.0%` on FMB-Deg), and both clean & degraded detection (`LLVIP-3463 -0.69%`, `LLVIP-Deg -0.38%`); (2) `SemanticMod` (`A5b`) suppresses clean artifacts (`NABF +18.9%` when removed) and preserves `SCD`; (3) Frequency decoupling (`A8`, strict `4,993,081 == 4,993,081` param parity) lifts Clean `SD/MI/SCD/VIF`, FMB-Deg `SD (+11.7%)`, Clean `LLVIP-3463 (+0.34% mAP50)`, and **`LLVIP-Deg 500 (+0.96% mAP50, Recall +1.39%)`**, while preventing glare/low-frequency halo leakage into `F_D`.

### Item 5: Hooked Intermediate Mechanism Visuals & 840-Pair Diagnostics (`results/p1_mechanism_diagnostics.csv`, `results/mechanism_vis/*.jpg`)

- `dp_ir_norm` selectively spikes on IR degradations (`Clean=7.38, S0=7.42, S2=7.36` -> `S1=15.41, S3=40.85, OOD1=27.44, OOD3=74.37`), while `dp_vi_norm` rises on dark/noisy VI (`OOD1=15.29, OOD3=12.78, S0=10.63`).
- `DG-HFI` gate `g_ir` throttles noisy/striped IR high-frequency injection by ~60–70% (`Clean=0.470, S0=0.603, OOD2=0.668` -> `S1=0.195, S3=0.194, OOD3=0.184`).
- `DCGF` shallow `w_vi` drops `0.049 -> 0.008` on `S0_LowLight` / `0.009` on `OOD1_ExtremeDark`, and `w_vis` shifts down on extreme dark (`0.874 -> 0.732/0.713`) and up under noisy/low-contrast IR (`S1=0.939, OOD2=0.952`).
- Heatmaps (`mech_overview_5scenarios.jpg`, `mech_ood_scenarios.jpg`, `mech_fd_antinoise_compare.jpg`) directly show `F_D (full_50k)` suppressing `S1` thermal snow and `S3` stripes where `A4a (no_dghfi)` leaks noise/stripes and `A8 (no_freq_decouple)` smears glare halos.

---

## 6. Code & Data Provenance Audit Summary (2026-12-03)

- **Remote Assets & Zero Leakage Verified (`hyhz`, read-only)**:
  - All 27 `*_final.pth` checkpoints under `runs/` verified non-empty with exact step counts (`15,000` / `50,000` / `5,000`) and parameter counts (`4,993,081` for `full_50k_dspf_df_d32`, `14,012,189` across 4 dicts for `fast_v4_baseline_bal` / `fast_baseline_aligned`).
  - Zero empty/0-byte output images across `outputs/DSPFusion_v1.0_official`, `full_50k_dspf_df_d32/eval_outputs`, `degraded_stress_full50k`, `ood_stress_280`, `detection_eval/clean_fused` (`3,463` per model), and `llvip_degraded_500` (`500` per model).
  - Dataset zero-leakage confirmed: `MSRS-train` (`1,083` pairs) has `0` filename-stem overlap and `0` MD5 overlap against `TNO (25)`, `RoadScene (50)`, `M3FD (300)`, `FMB (280)`, and `LLVIP_test (3,463)`. LLVIP YOLO label audit confirmed `3,463` non-empty label files (`8,302` boxes) and `500` subsampled files (`1,224` boxes).
  - Local `src/eval_unified.py` (`9,901` bytes) synced from remote; SHA256 hashes of all 13 scripts in `src/*.py` match remote byte-for-byte.
- **Metric Recomputation & Aggregation Verified (`task-303`)**:
  - Sample `eval_single_pair` recomputation (10 samples each across `p1_clean_655_per_image.csv`, `p1_fmb_deg_per_image.csv`, `p1_fmb_ood_per_image.csv`) matched CSVs within `max_abs_diff <= 3.553e-15`.
  - Full CSV re-aggregation (`full_50k_dspf_df_d32_655.csv`, `DSPFusion_v1.0_official_655.csv`, `p1_fmb_deg_by_scenario.csv`, `p1_fmb_ood_280.csv`) matched within `max_abs_diff <= 7.105e-15`; all 60 rows of `p1_paired_significance.csv` (`Delta`, `t_stat`, `p_ttest`, `p_wilcoxon`) matched within `max_abs_diff <= 1.421e-14`.
- **Code-Level Verification Notes**:
  - `DDPM.forward` (`DSPFusion/ldm/cddpm.py`) only uses input tensor batch dimension in eval mode (`max_abs_diff = 0.000e+00` between padded and unpadded `diffusion(...)` on non-multiple-of-8 `TNO 05.png`).
  - Live `DSPFusion` profiling (`TF32=False`) reproduced Table 1 (`14.0122M` params, `14.4192G` `thop` MACs at `128×128`, `65.15ms / 167.8MB` at `128×128`, `183.83ms / 2050.4MB` at `640×480`); `LAMF` `24.8728G` MACs reflects authoritative analytical Mamba SSM compensation (`GLOBAL_BASELINE_MEMORY.md`).
  - `eval_unified.py`: `compute_nabf` applies uniform `wt_max = np.maximum(wtA, wtB)` numerator weighting; `compute_niqe_proxy` returns local $7\times 7$ Gaussian standard deviation mean `LocalContrast`; `SFDPM` `local_ctx` uses sequential `DWConv3x3 -> GELU -> DWConv5x5`.

---

## 7. Stage-1 Zero-Training Closure Supplement (`2026-12-04`)

### A. Unified Controlled Efficiency Benchmark (`eval_stage1_closure.py`, `cudnn.benchmark=False`, `allow_tf32=False`)

| Resolution (`H×W`) | `DSPFusion_v1.0_official` | `full_50k_dspf_df_d32` | `full_50k_no_sfdpm` | Speedup / VRAM (`50k vs DSPF`) |
|---|---|---|---|---|
| `128×128` | `65.34 ms / 15.30 FPS / 167.8 MB` | **`27.92 ms / 35.81 FPS / 92.5 MB`** | `25.09 ms / 39.86 FPS / 91.1 MB` | **`-57.3%` latency, `-44.9%` VRAM** |
| `640×480` | `186.50 ms / 5.36 FPS / 2050.4 MB` | **`156.59 ms / 6.39 FPS / 1251.8 MB`** | `143.99 ms / 6.95 FPS / 1250.4 MB` | **`-16.0%` latency, `-38.9%` VRAM** |
| `800×600` | `282.28 ms / 3.54 FPS / 3169.0 MB` | **`243.37 ms / 4.11 FPS / 1940.7 MB`** | `223.90 ms / 4.47 FPS / 1939.2 MB` | **`-13.8%` latency, `-38.8%` VRAM** |
| `1280×1024` | `732.55 ms / 1.37 FPS / 8546.7 MB` | **`659.74 ms / 1.52 FPS / 5252.2 MB`** | `608.67 ms / 1.64 FPS / 5250.8 MB` | **`-9.9%` latency, `-38.5%` VRAM** |

- **Clean `655` Real-Dataset Timing Note**: Before `19:34 CST` (uncontended GPU 0), `full_50k` decisively outperformed `DSPFusion_official` on variable-size `TNO` (**`166.57 ms` vs `212.02 ms`, `-21.4%`**) and `RoadScene` (**`105.62 ms` vs `190.87 ms`, `-44.7%`**), confirming our earlier `train_fast_compare.py` `TNO/RoadScene` slowdown (`0.41s/0.52s`) was purely a `cudnn.benchmark=True` per-shape search artifact. From `19:34 CST` onward, external Stage-2 preparation (`cache_m3fd_stage1.py`, then `train_stage2.py`) continuously occupied GPU 0 (`70%–81%`), contaminating post-`19:34` `full_50k` `M3FD`/`FMB` timings (`586.51 ms` / `381.28 ms` vs fixed-size `800×600` uncontended `243.37 ms`). Re-run `eval_stage1_closure.py --mode efficiency` when GPU 0 is idle if `M3FD/FMB` wall-clock numbers are needed in a table.

### B. Degradation Classifier (`deg_enc`) & `OneStepSemanticRectifier` Fidelity

- **Degradation Classifier (`results/p1_deg_confusion.csv`, FMB `N=280, seed=2028`)**:
  - `IR_4Class_Constrained`: **Top-1 = `85.00%`, Macro-F1 = `0.8430`** (`Norm=52.9%`, `ThermalNoise=87.1%`, `Stripe=100.0%`, `LowContrast=100.0%`). Raw 5-logit `IR_4Class_Raw5`: **Top-1 = `84.64%`** (only `1/280` out-of-range class-4 prediction).
  - `VI_5Class`: **Top-1 = `63.57%`, Macro-F1 = `0.6316`** (`HazeRain=100.0%`, `Glare=85.7%`, `Norm=53.6%`, `BlurNoise=48.2%`, `LowLight=30.4%` — main confusion is FMB daylight dark scenes vs `LowLight` on lightweight `0.05M` encoder trained on MSRS `160×160` patches).
- **One-Step Semantic Rectifier (`results/p1_prior_rectifier_eval.csv`)**:
  - Jointly trained `SemanticPriorEncoder` (`use_norm=True` `LayerNorm`) already exhibits strong degradation invariance (`cos(sp_lq, sp_gt) = 0.9997`, `L1 = 0.0032` on `FMB-Deg 280`; `cos = 0.9996`, `L1 = 0.0037` on `FMB-OOD 280`).
  - `OneStepSemanticRectifier` acts as a near-identity residual stabilizer (`S0_LowLight_VI` `L1: 0.0051 -> 0.0050`, `-1.7%`; `OOD1_ExtremeDark` `L1: 0.0042 -> 0.0040`, `-18.2%` mean per-image drop; `Clean` perturbation only `0.0006` L1), complementing `A3_no_rect` (`Clean NABF 0.3565 -> 0.4231`) without overclaiming a large pre-rectification collapse.

### C. Refreshed Mechanism Heatmaps & Qualitative Zoom-in Strips

- **Unclipped Mechanism Heatmaps (`results/mechanism_vis/*.jpg`)**: Widened row-label column (`185 -> 255px`); `mech_overview_5scenarios.jpg` & `mech_ood_scenarios.jpg` verified unclipped.
- **Clean 4-Dataset Zoom Strips (`results/visuals_clean_zoom/*.jpg`)**: `clean_zoom_TNO_14.jpg`, `clean_zoom_RoadScene_FLIR_06325.jpg`, `clean_zoom_M3FD_00202.jpg` (clearly shows `DSPF_Official` sky smudge artifact vs clean `DSPF-DF_50k` sky + sharp zoomed pedestrians), `clean_zoom_FMB_00207.jpg`.
- **Core Ablation Zoom Strips (`results/visuals_ablation/*.jpg`)**: `ablation_S0_LowLight_VI_00043.jpg`, `ablation_S1_Glare_Noise_00044.jpg`, `ablation_S3_DarkBlur_Stripe_00046.jpg` (`Full_50k` vs `A1_no_deg`, `A4b_no_Ret`, `A8_no_FD`, `50k_no_SFDPM`).

---

## 8. Next Research Stage (Thesis §3.3 Feature-Level Joint Fusion-Detection & Optional SOTA Expansion)

- **Stage-2 (§3.3)**: Connect `DSPF-DF (full_50k)`'s **`F_D (B, 64, H, W)`** (verified at `10.99 GB` VRAM under `640×640 AMP`) into the `YOLO11s` backbone/neck with detection supervision so detection gradients directly refine `F_D` for degraded night pedestrian detection (resolving the `OOD2`/zero-shot domain gap).
- **Item 1 (Deferred per User)**: Expand cross-method SOTA comparison table on `Clean 655`, `FMB-Deg (280)`, and `LLVIP-Deg (500)` to 6–8 representative methods (`CDDFuse`, `LAMF`, `DSPFusion`, `SeAFusion`, `TarDAL`, `EMMA`, `Text-IF`, etc.).
