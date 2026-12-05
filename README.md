# My-Research
用于全自动科研

本仓库汇总面向复杂退化场景的红外-可见光图像融合与下游检测联合研究的核心代码、定量实验结果、机理可视化图表及阶段性论文草稿。

## 仓库结构

- [stage1/](stage1/README.md)：**已完成（Stage-1）** —— 面向退化场景的轻量级双先验与频域解耦红外-可见光图像融合网络 `DSPF-DF v4`，包含完整架构与损失源码、控制变量消融脚本、多基准评测结果 CSV、机理热力图与局部放大对比图、[stage1/CHECKPOINT.md](stage1/CHECKPOINT.md) 以及论文初稿 [stage1/docs/paper_draft_stage1.md](stage1/docs/paper_draft_stage1.md)。
- `stage2/`：**待合入（Stage-2）** —— 预留用于后续特征级联合融合与下游目标检测协同微调工作。

## Stage-1 (`DSPF-DF v4`) 核心实证摘要

以下指标均在单卡 NVIDIA RTX 3090（24 GB）上于禁用 `cudnn.benchmark` 与 TF32 的统一受控口径下实测，全基准融合指标均由落盘 8-bit PNG 重新读取为 `float32` 计算（详见 [stage1/CHECKPOINT.md](stage1/CHECKPOINT.md)）：

| 评测维度 | 对比对象 / 基准 | 核心指标（DSPF-DF `full_50k`） | 相对 `DSPFusion_v1.0_official` 变化 / 备注 |
| --- | --- | --- | --- |
| 模型复杂度 | 理论参数 / $128^2$ MACs | **`4.9931M`** Params / **`8.6423G`** MACs | 参数量 `-64.4%` (`14.0122M`)，MACs `-40.1%` (`14.4192G`) |
| 推理效率 (`640×480`) | `cudnn.benchmark=False, TF32=False` | **`156.59 ms`** / **`1251.8 MB`** VRAM | 延迟 `-16.0%` (`186.50 ms`)，显存 `-38.9%` (`2050.4 MB`) |
| 标准干净融合 (`Clean 655`) | `TNO + RoadScene + M3FD + FMB` | `VIF = 0.9371` / `Qabf = 0.6859` / `SSIM = 1.3927` / `NABF = 0.2986` | `VIF` `#1`、`Qabf` `#1`、`NABF` 降低 **`-49.2%`** (`0.5877`) |
| 可控多退化 (`FMB-Deg 280`) | `S0–S3` 四类退化 (`seed=2026`) | `MI = 1.8863` / `VIF = 0.6604` / `Qabf = 0.5114` / `SSIM = 1.3529` / `NABF = 0.3027` | 关键保真与低伪影指标全面 `#1` |
| 真实夜间 (`LLVIP-RealNight-500`) | LLVIP 测试集均匀抽样 500 对 | `MI = 3.2639` / `VIF = 1.0396` / `Qabf = 0.7280` | 对比 `CDDFuse`/`LAMF`/`DSPFusion` 均居 `#1` |
| 下游零样本检测 (`LLVIP-3463`) | COCO 预训练 `YOLO11s` (`person`) | `mAP50 = 0.8108` / `mAP50-95 = 0.5284` | 超越 `VI` (`0.7958`)、`IR` (`0.8036`) 与 `DSPFusion` (`0.8089`) |

## 快速导航

- Stage-1 详细说明与复现命令：[stage1/README.md](stage1/README.md)
- Stage-1 完整实验台账与消融汇总：[stage1/CHECKPOINT.md](stage1/CHECKPOINT.md)
- Stage-1 论文草稿：[stage1/docs/paper_draft_stage1.md](stage1/docs/paper_draft_stage1.md)
