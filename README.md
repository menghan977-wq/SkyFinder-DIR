# SkyFinder 温度回归项目

## 提交材料

- [正式英文报告（PDF）](deliverables/SkyFinder_take_home_report.pdf)
- [复现附件（ZIP）](deliverables/SkyFinder_reproducibility.zip)，内含冻结划分、训练代码、日志、预测和结果核验脚本。

Vanilla 的归档权重保存在 `outputs/core5_90ep/vanilla/vanilla_90ep_final.tar.gz`。其中的检查点可按需解包；随报告提供的训练历史覆盖第 1–89 轮。

## 研究目标与当前结论

用一张 SkyFinder 户外摄像头图像估计拍摄时的气温（°C）。本项目把 DIR 的连续标签平滑方法迁移到温度回归，检验两个问题：提高稀有温度样本的训练权重能改善多少预测误差？在相同重加权基础上，利用相邻温度的标签或特征统计还能带来多少收益？

在同一批 1,771 张测试图像上，逆平方根频率加权（SQINV）取得五组中最低的总体 MAE，从 Vanilla 的 4.733°C 降至 4.196°C。联合使用 LDS 和 FDS 后，82 张少样本温区图像的 MAE 从 SQINV 的 6.807°C 降至 6.538°C，但总体 MAE 升至 4.451°C。五组均采用 seed=0，这组比较仍需多次独立训练验证。

| 想了解什么 | 从哪里读起 |
|---|---|
| 申请用英文短报告，含方法、结果、局限与改进 | [SkyFinder take-home report](deliverables/SkyFinder_take_home_report.md) |
| 数据如何清洗、分组和冻结 | [温度分布](outputs/skyfinder_eda/README.md) · [正式划分审计](skyfinder-dir/data/split_audit.json) |
| 五组结果及其来源 | [分组指标与分析](outputs/core5_table2/table2_report.md) · [预测核验与运行参数](outputs/core5_table2/verification.json) |
| 原始实验计划与代码入口 | [实验计划](EXPERIMENT_PLAN.md) · [五组运行器](skyfinder-dir/run_core5.py) |

五组均配置 90 epochs，初始 LR 0.001，在代码 epoch 60/80 衰减。已保存结果记录的平滑核为 Gaussian，窗口 9、σ=1。四个加权模型保留了完整的 90 轮训练历史，Vanilla 的独立测试结果目录保留了预测和运行参数。

运行说明见 [CORE5_RUN.md](skyfinder-dir/CORE5_RUN.md)，原 RunPod 执行方式见 [RUNPOD_CORE5.md](skyfinder-dir/RUNPOD_CORE5.md)。

另有独立的 [zero-shot 多峰计划](ZERO_SHOT_PLAN.md)：四套各 6,000 张的训练子集已构建并通过数据审计，正式数据位于 `outputs/zero_shot_clean/`；首次审计失败的候选版 `outputs/zero_shot/` 仅保留记录。尚未接入专用训练入口或启动 zero-shot 训练，不属于上述五组 90-epoch 主实验。

## 文件层级与用途

```text
项目根目录/
├── README.md                         当前范围、目录含义与实验状态
├── EXPERIMENT_PLAN.md                五组配置、训练预算、后续分析要求
├── DIR.pdf                           参考论文
├── data/                             原始数据，训练输入的图片根目录
│   ├── complete_table_with_mcr.csv    原始温度元数据
│   └── skyfinder/                    原始相机图片，保持路径和内容
├── skyfinder-dir/                    当前可执行训练代码
│   ├── run_core5.py                  五组正式实验入口，固定 90 epochs / 60、80
│   ├── run_core5_runpod.sh           RunPod 环境检查、冻结划分核验、训练及结果验证
│   ├── audit_core5_data.py           核验旧划分 SHA-256、样本数、分组及图片
│   ├── verify_core5.py               训练完成后核验五组配置、历史和预测指标
│   ├── train.py                      训练、验证、最佳模型测试与检查点保存
│   ├── datasets.py                   图片读取、增强、温度标签和 LDS 样本权重
│   ├── resnet.py                     ResNet-50 回归网络和 FDS 接入
│   ├── fds.py                        按温度 bin 更新与平滑特征统计量
│   ├── loss.py / utils.py            损失函数、学习率、LDS 平滑等工具
│   ├── reporting.py                  每组预测、指标表及图的导出
│   ├── run_table2.py / resampling.py  五组入口依赖的兼容执行器及其导入依赖
│   ├── requirements-core5.txt        数据和报告依赖；沿用原 GPU PyTorch 环境
│   ├── *.md                          代码、运行和迁移说明
│   ├── data/                         已冻结的正式实验元数据，不重新生成
│   │   ├── skyfinder.csv             唯一正式总索引：路径、温度、bin、split、相机等
│   │   ├── train.csv / val.csv / test.csv  原划分的独立表
│   │   ├── *counts.csv / split_*     bin、shot、划分统计及审计
│   │   ├── statistical_baseline_*    原统计基线，保留作数据参考
│   │   └── create_*.py / preprocess_*.py  原构建流程，仅供追溯；不要重跑覆盖划分
│   └── checkpoint/core5_90ep/        新五组结果，当前为空
├── scripts/                          保留的数据清洗、图片核验和分布分析脚本
├── outputs/                          可复用数据审计和当前维护记录
│   ├── core5_90ep/                  Vanilla 测试结果等运行产物
│   ├── core5_table2/                五组正式比较、完整指标和核验记录
│   ├── skyfinder_audit/              清洗、图片匹配、实体核验与有效样本索引
│   ├── skyfinder_eda/                温度分布、相机分布和 1°C bin 决策
│   ├── skyfinder_split_dir/          前期划分分析；正式划分以 skyfinder-dir/data 为准
│   ├── data_transfer_audit/          RunPod/本地图片与冻结元数据的传输审计
│   └── project_organization/        历次整理记录；cleanup_20261012 为本次逐项清单与哈希
├── final_results_backup/             四个加权模型的结果归档
├── deliverables/                     英文短报告、RunPod 代码包和数据修复包
└── archive/                          历史材料，不纳入当前五组主结果
    ├── exploratory_18methods_20261012/ 本次归档：18组结果、旧报告、特征分析、旧包和脚本
    └── 其他历史目录/                 原下载备份、旧版本、试跑及已撤下的 missing-range 实验
```

`run_table2.py` 和 `resampling.py` 虽然支持旧方法，但仍被新入口导入，不能直接删除。主实验只用 `run_core5.py`，不会生成 SMOTER/SMOGN 清单。

## 数据不变与结果层级

总样本 81,046：train 77,504，validation 1,771，test 1,771。
分组为 CamId + capture date；bin_id = floor(TempM_C + 28)，每 bin 1°C。
本次对正式 data/ 内全部 CSV 和 JSON 做了清理前后 SHA-256 比较，全部相同；未修改原始图片。
核验记录见 [verification.json](outputs/project_organization/cleanup_20261012/verification.json)。

训练后 `checkpoint/core5_90ep/<method>/` 中：

- `ckpt.pth.tar`：最新一轮状态；`ckpt.best.pth.tar`：验证 MAE 最佳状态。
- `epochs/epoch_NNNN.pth.tar`：每轮独立完整 checkpoint，包含模型/FDS、优化器、随机状态、配置和历史；可从任意轮次建立分支续训，见 [CHECKPOINT_RESUME.md](skyfinder-dir/CHECKPOINT_RESUME.md)。新五组与后续 zero-shot 共用该保存机制。
- `training_history.csv` / `training.log`：每轮训练、验证指标和运行日志。
- `test_predictions.csv`：最佳验证模型逐测试样本的预测与误差。
- `test_metrics.json`、`test_*metrics.csv`、`test_top_errors.csv`：总体、shot、bin、相机和最大误差结果。
- `*.png`：训练曲线、预测散点和分组误差图。
- `results_manifest.json`：该组结果文件清单。

结果根目录的 `table2_*.csv` 是兼容旧 schema 的五组汇总表，不代表 18 个新实验。
`core5_verification.json` 和 `core5_summary.md` 由验证器在训练成功后生成。

## 历史结果及清理范围

旧 18 组 30-epoch 结果完整移至 `archive/exploratory_18methods_20261012/skyfinder-dir/checkpoint/table2_30ep/`。
其中 `rrt_stage1_fds` 是辅助阶段，不算第 19 个方法。旧报告、交付包和 FDS 特征分析也一并归档，作为探索性结果。
这些旧模型不能充当新 90-epoch 主实验的结果；新的 feature analysis 需要新的 checkpoint。
归档脚本保留原始路径逻辑，属于历史快照；如需重建旧报告，应在独立恢复目录中恢复原布局。

已删除可重新生成的 `__pycache__`、`.pyc` 和 Finder `.DS_Store`；保留唯一的历史实验与审计证据。
本次移动还修正了相关相对符号链接，原始图片目录未参与清理。
