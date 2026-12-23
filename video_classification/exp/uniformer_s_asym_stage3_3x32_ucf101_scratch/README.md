# UniFormer-S · Stage 3 非对称全局注意力

从 video_classification 目录运行，沿用原有 vis 环境。

```bash
cd /root/data/ucf101/UniFormer/video_classification
expdir=exp/uniformer_s_asym_stage3_3x32_ucf101_scratch
bash "$expdir/smoke.sh"
bash "$expdir/benchmark.sh"
bash "$expdir/benchmark.sh" --amp --batch 1 32 --iters 50
bash "$expdir/run.sh"
# 可选，默认评估第 150 轮，也可在末尾指定本实验的 checkpoint
bash "$expdir/test.sh"
```

Stage 3 的 8 个块保留 5 个头，每头 Q/K 为 32 维、V 为 64 维。单次投影从 320 维映射到 640 维，分成 160、160、320 维。注意力缩放为 1/√32，保留 392×392 的全局注意力矩阵。Stage 1、2、4 和分类头沿用原版。训练从头开始，原版 QKV 权重形状不兼容。输出写入 outputs/ucf101_uniformer_s_asym_stage3_3f_scratch。

自检预期三条 PASS，覆盖参数差异、前向、梯度和一次 AdamW 更新。自检和测速均使用随机输入及随机初始化，不需要数据集或权重。测速默认关闭 AMP，使用 batch 1 和 32。每个模型预热 20 次，交替测 6 轮，取每轮平均耗时的中位数。仅计 GPU 模型前向，不含解码和传输。speedup 大于 1 表示新模型更快。建议在空闲 GPU 上运行，若显存不足可用 --batch 1 8。实际精度需要训练后评估。
