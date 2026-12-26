# Lightweight_AD (BDD-OIA 4-label action classification)

统一的多标签分类训练/评测框架，用于第四章“视觉神经网络轻量化”实验。所有模型均从随机初始化开始训练（不加载预训练权重），输入图像统一 resize 为 **256×144（宽×高，即 H=144, W=256）**，全量数据集汇总计算指标。

## 目录

```
Lightweight_AD/
├── datasets/bdd_oia.py        # BDD-OIA lastframe 多标签 Dataset（过滤 confuse 样本，水平翻转交换 left/right）
├── models/
│   ├── build_model.py         # 10 个模型的统一工厂，随机初始化
│   ├── backbone_uniformer.py  # 官方 2D UniFormer（已适配非方形 144x256 输入）
│   └── backbone_uniformer_light.py  # 官方 2D UniFormer-Light（XXS）
├── utils/
│   ├── engine.py              # 训练/验证循环（bf16/fp16 AMP）
│   ├── metrics.py             # 全局多标签指标（per-class / macro / overall / micro F1 + P/R）
│   ├── logger.py              # train.log + metrics.csv
│   └── seed.py
├── configs/default.yaml       # 默认超参数
├── train.py                   # 训练入口（支持断点续训、TensorBoard、best/last）
├── evaluate.py                # 在 val/test 上全局汇总评估
├── analyze_dataset.py         # 数据集统计/可视化
├── preprocess_bdd_resize.py   # 批量预 resize 数据集到 256×144（H=144,W=256）
├── evaluate_checkpoints.py    # 逐个评估定期保存的 checkpoint（每5 epoch test 曲线）
├── run_experiments.sh         # 顺序批量训练 10 个模型 + 自动测试 + 汇总
├── run_xxs_xs_swin.sh         # 顺序训练 UniFormer-XXS/XS + Swin-T（每10epoch存ckpt并测test）
└── summarize_results.py       # 生成 experiments/summary.csv 与 summary.md
```

## 支持模型

`deit_192 / deit_256 / deit_320 / deit_384 / mobilenetv3_large_100 / densenet121 / resnet18 / resnet34 / uniformer_xxs / uniformer_xs / uniformer_small / swin_t`

所有模型输出 `[B, 4]` logits，损失为 `BCEWithLogitsLoss`，评估时 `sigmoid(logits) >= 0.5`。

## 数据约定

- `data_root=/root/data/ucf101/lastframe_144x256`（由 `preprocess_bdd_resize.py` 从原始 `lastframe` 预生成：H=144、W=256、JPEG q95，共 23408 张，约 434MB；原始数据在 `/root/data/ucf101/lastframe` 保留未动）
- 默认 `pre_resized: true`，Dataset 直接读取已 resize 的小图并跳过运行时 Resize；若 `data_root` 指向原始 1280×720 数据，设 `pre_resized: false` 即可恢复在线 resize
- 默认过滤 `category[4]=1` 的 confuse 样本（与官方 BDD-OIA / STEEX 一致）：可用 train=16028 / val=2259 / test=4548
- 图像实际尺寸 1280×720 → resize 到 **(H=144, W=256)**（对应宽×高 256×144）
- 训练增强：轻度 ColorJitter，`p=0.5` 水平翻转并**同步交换 left/right 标签**；无垂直翻转/随机裁剪/Mixup/CutMix
- 验证/测试：仅 resize + ToTensor + Normalize

## 指标定义（整个数据集汇总后计算，非 batch 平均）

- 每类 `*_f1` / `*_precision` / `*_recall`（forward/stop/left/right）
- `macro_f1 = mean(4 类 F1)`，`macro_precision` / `macro_recall`
- `micro_f1 = sklearn f1_score(..., average='micro')`
- `overall_f1 = sklearn f1_score(..., average='samples')`（与 BDD-OIA 官方 `test.py` 的 Overall 定义一致）

## 使用

```bash
cd /root/data/ucf101/Lightweight_AD
conda activate vis

# 预 resize 数据集（原始 lastframe 不变；默认生成 lastframe_144x256）
python preprocess_bdd_resize.py --workers 16

# 数据集统计
python analyze_dataset.py --out experiments/dataset_stats.json --visualize 8

# 训练 ResNet-18（默认读取 configs/default.yaml）
python train.py --model resnet18

# 快速冒烟（CPU 也支持）
python train.py --model resnet18 --epochs 2 --batch-size 4 --num-workers 0 --no-amp \
  --max-train-batches 4 --max-val-batches 2 --output-dir experiments/_smoke_resnet18

# 断点续训（默认读取 <exp-dir>/last.pth）
python train.py --model resnet18 --resume --output-dir experiments/resnet18_seed42

# 评估（默认加载 best.pth，在 test 上汇总计算）
python evaluate.py --exp-dir experiments/resnet18_seed42 --split test

# 每5个epoch在测试集上评估（需要训练时加 --save-epoch-period 5）
python train.py --model uniformer_small --save-epoch-period 5 --output-dir experiments/uniformer_small_curve
python evaluate_checkpoints.py --exp-dir experiments/uniformer_small_curve --split test --every 5

# 顺序跑全部 10 个模型（自动测试并汇总），或只跑指定模型
bash run_experiments.sh
bash run_experiments.sh resnet18 deit_192

# 结果汇总（也会在 run_experiments.sh 结束时自动执行）
python summarize_results.py
```

`run_experiments.sh` 行为说明：
- 每5 epoch 测试曲线：训练默认只存 `best.pth`/`last.pth`；加 `--save-epoch-period 5` 后会在 `<exp-dir>/epoch_checkpoints/` 保存 `epoch_0005.pth`、`epoch_0010.pth`…；`evaluate_checkpoints.py` 逐个加载并输出终端表格及 `test_every5_curve.csv/json`；加 `--include-best-last` 可一并评估 best/last。历史实验（如 `uniformer_small_seed42`）未保存周期 ckpt，无法回溯中间 epoch
- 默认顺序：deit_192 → deit_256 → deit_320 → deit_384 → mobilenetv3_large_100 → densenet121 → resnet18 → resnet34 → uniformer_xxs → uniformer_small
- 已完成的实验（metrics.csv 最后 epoch ≥ 目标 epoch）自动跳过
- 不完整实验默认跳过；`RESUME=1 bash run_experiments.sh ...` 续训（同一配置），`RESTART=1 bash run_experiments.sh ...` 会先把旧目录备份为 `*_backup_时间戳` 再从头训练
- 每个模型训练后自动运行 `evaluate.py --split test` 生成 `test_metrics.json`
- 支持环境变量：`SEED=42`、`EPOCHS=100`、`BATCH_SIZE=128`、`NUM_WORKERS=8`、`SKIP_TEST=1`、`CONTINUE_ON_ERROR=1`、`SAVE_EPOCH_PERIOD=10`（每10 epoch存周期ckpt）、`EVAL_EVERY=10`（训练后每10 epoch在test上评估并输出 `test_every10_curve.csv/json`）、`TRAIN_EXTRA_ARGS="..."`；结束后生成 `experiments/summary.csv`、`experiments/summary.md` 并打印 Markdown 表格

命令行覆盖配置：`--model/--epochs/--batch-size/--num-workers/--lr/--weight-decay/--seed/--output-dir/--device/--amp/--no-amp`，或使用 `--set key=value` 覆盖任意 YAML 字段（如 `--set image_size=[144,256]`）。

每个实验目录 `experiments/<model>_seed<seed>/` 自动包含：`config.yaml`、`train.log`、`metrics.csv`、`best.pth`、`last.pth`、`tensorboard/`。`train.log` 会记录训练开始/结束时间、每个 iter/epoch 的累计耗时、平均 epoch 耗时、预计剩余时间（ETA）和预计完成时间；`metrics.csv` 额外记录 `epoch_time_s`、`elapsed_total_s`、`eta_s`。TensorBoard：`tensorboard --logdir experiments/<exp>/tensorboard`。

注：轻量化指标（MACs/FLOPs/延迟/显存/吞吐）脚本暂未实现，待效果验证后再补。
