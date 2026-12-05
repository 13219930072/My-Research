# Stage-1: 面向退化场景的双先验与频域解耦红外-可见光融合网络 (`DSPF-DF v4`)

本目录保存第一阶段融合研究的全部核心代码、实验汇总 CSV、论文配图与技术文档。

> 说明：由于文件体积限制，原始数据集（`MSRS-train`、`TNO`、`RoadScene`、`M3FD`、`FMB`、`LLVIP_test`）与训练权重（`*.pth`）未纳入 Git 版本控制，仅托管可复现源码、定量评测表格与论文级可视化图件。

---

## 1. 核心方法组件

1. **轻量化空间-频域双先验与单步语义稳定（`SFDE` + `SFDPM` + `OneStepSemanticRectifier`）**：联合原始图像与高通残差提取 $4\times 4$ 空间退化网格（`0.0518M`），驱动多尺度编码端空间自适应调制；用带 `LayerNorm` 的语义编码器与单步残差矫正器（`0.1746M`）替代两阶段 10 步隐空间扩散先验模型，实现单阶段端到端训练。
2. **退化置信门控跨模态融合（`DCGF`：`DegGate` + `SemanticMod`）**：在四尺度编码特征交互处联合双模态特征与上采样退化网格预测像素级软权重，并施加基于矫正语义的通道调制，避免高退化模态污染融合流。
3. **高低频特征解耦重建与 `F_D` 接口（`AxialIllum + Retinex` 与 `DG-HFI v4 + NAFDetail`）**：解码表层特征切分为低频照度支路（轴向卷积 + Retinex 乘性增益）与高频细节支路（双极性退化门控注入 + SimpleGate 抑噪块），直出校准至 `[0, 1]` 的融合图像（无需测试期 `min-max` 拉伸）与 `64` 通道抗噪高频特征 $F_D \in \mathbb{R}^{B\times 64\times H\times W}$。

---

## 2. 目录与源码索引

- [CHECKPOINT.md](CHECKPOINT.md)：第一阶段（Phase A–D、P0 单变量解耦、P1 分场景/OOD/机理分析、零训练收口补强）完整实验台账。
- [docs/paper_draft_stage1.md](docs/paper_draft_stage1.md)：第一阶段融合论文草稿（含摘要、引言、方法推导、实验表与参考文献）。
- `results/`：精选定量结果 CSV（655 对公开基准、15k 控制变量消融、50k 对比、`FMB-Deg`/`FMB-OOD`/真实夜间拆表、`LLVIP` 零样本检测、配对显著性检验、退化分类与语义矫正评估）及出版级配图（`figures/`、`mechanism_vis/`、`visuals_clean_zoom/`、`visuals_ablation/`、`visuals_full50k/`、`visuals_ood/`、`visuals_det/`）。

### `src/` 源码脚本说明（共 14 个）

| 脚本 | 功能说明 |
| --- | --- |
| [src/dspf_df_arch.py](src/dspf_df_arch.py) | `DSPF-DF v4` 主干网络定义（含 `SFDE`、`SFDPM`、`OneStepSemanticRectifier`、`DCGF`、`AxialIllum`、`DG-HFI v4`、`NAFDetail` 与消融开关） |
| [src/losses_df.py](src/losses_df.py) | 面向干净参考真值的联合物理退化损失 `DSPFDFLossV4`（亮度、色彩、多尺度梯度/拉普拉斯、SF/STD、平坦区噪声门控、语义矫正与分类损失） |
| [src/degradation_aug.py](src/degradation_aug.py) | `MSRS-train` 在线物理退化合成（暗光、强光反射、雨雾、模糊；热噪、条纹、低热对比度）与可复现评测退化生成器 |
| [src/train_fast_compare.py](src/train_fast_compare.py) | 单阶段训练与多公开基准统一评测主入口（支持 50k 主训、15k 单变量消融训练与基线评测） |
| [src/eval_unified.py](src/eval_unified.py) | 统一 8-bit PNG 落盘重读融合指标评测模块（`EN`, `SD`, `SF`, `MI`, `SCD`, `VIF`, `Qabf`, `SSIM`, `AG`, `NABF` 与 `LocalContrast`） |
| [src/eval_degraded_stress.py](src/eval_degraded_stress.py) | `FMB-Degraded (280, seed=2026)` 四场景可控退化压力测试与对比条带生成 |
| [src/eval_p0_minmax.py](src/eval_p0_minmax.py) | P0-1 测试期 `min-max` 后处理 2×2 解耦对比验证脚本 |
| [src/eval_p1_scenarios_ood.py](src/eval_p1_scenarios_ood.py) | `FMB-Deg` 分场景拆表、`FMB-OOD (280)`、`RealNight` 及双侧配对 `t` / Wilcoxon 显著性检验 |
| [src/eval_llvip_deg_by_scenario.py](src/eval_llvip_deg_by_scenario.py) | `LLVIP-Degraded (500)` 按 `S0–S3` 分场景目标检测统计脚本 |
| [src/eval_stage1_closure.py](src/eval_stage1_closure.py) | 统一受控多分辨率效率基准（`cudnn.benchmark=False, TF32=False`）、退化编码器混淆矩阵、`OneStepRectifier` 保真度及局部放大对比图生成 |
| [src/gen_llvip_fused.py](src/gen_llvip_fused.py) | `LLVIP_test (3,463)` 与 `LLVIP-Deg (500)` 融合图像生成及 `F_D` 下游梯度/显存桥接冒烟检查 |
| [src/run_yolo11_llvip.py](src/run_yolo11_llvip.py) | 基于 `YOLO11s` 的 `LLVIP` 行人零样本检测与可视化脚本 |
| [src/profile_compare.py](src/profile_compare.py) | 参数量、`thop` MACs 与单卡固定分辨率延迟/峰值显存分析脚本 |
| [src/vis_mechanisms.py](src/vis_mechanisms.py) | 前向挂钩提取中间退化先验 `dp_grid`、门控 `g_ir`/`w_vis` 与高频特征 `F_D` 并生成机制热力图 |

---

## 3. 运行环境与复现命令

### 依赖环境
- Python 3.9+，PyTorch 2.3.1（CUDA），`torchvision`、`numpy`、`opencv-python`、`scipy`、`thop`、`ultralytics`（`YOLO11s` 检测评测）

### 常用复现命令示例

```bash
# 1. 全量 50k 主模型训练与 Clean 655 评测（单卡）
CUDA_VISIBLE_DEVICES=0 python src/train_fast_compare.py \
  --arch dspf_df_v4 --dim 32 --balanced \
  --run_name full_50k_dspf_df_d32 --save_dir runs/full_50k_dspf_df_d32 \
  --total_iters 50000 --batch_size 8 --patch_size 160 --lr 2e-4 \
  --eval_datasets TNO RoadScene M3FD FMB

# 2. 15k 等算力单变量消融（以移除 DG-HFI 为例）
CUDA_VISIBLE_DEVICES=0 python src/train_fast_compare.py \
  --arch dspf_df_v4 --dim 32 --balanced --no_dghfi \
  --run_name abl_A4a_no_dghfi --save_dir runs/abl_A4a_no_dghfi \
  --total_iters 15000 --batch_size 8 --patch_size 160 --lr 2e-4

# 3. FMB-Degraded (280) 可控多退化压力测试
CUDA_VISIBLE_DEVICES=0 python src/eval_degraded_stress.py \
  --official_ckpt_dir DSPFusion/ckpt \
  --df_arch dspf_df_v4 --df_dim 32 \
  --df_ckpt runs/full_50k_dspf_df_d32/full_50k_dspf_df_d32_final.pth \
  --seed 2026

# 4. 分场景 / OOD / 真实夜间 / 配对显著性评测
CUDA_VISIBLE_DEVICES=0 python src/eval_p1_scenarios_ood.py

# 5. 中间机制统计与热力图可视化
CUDA_VISIBLE_DEVICES=0 python src/vis_mechanisms.py

# 6. 受控效率基准、先验保真度与论文局部放大图生成
CUDA_VISIBLE_DEVICES=0 python src/eval_stage1_closure.py --mode all

# 7. LLVIP 下游融合生成与 YOLO11s 零样本检测
CUDA_VISIBLE_DEVICES=0 python src/gen_llvip_fused.py --mode bridge_check
CUDA_VISIBLE_DEVICES=0 python src/run_yolo11_llvip.py --dataset_dir /path/to/LLVIP_test --fused_dir /path/to/fused
```
