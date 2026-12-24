# 方案 D + CGTD-A

保留方案 D 的非对称注意力。仅 Stage 3 的 8 个 FFN 采用共性宽度 1280、差异宽度 320，差异分支共享前 320 个隐藏通道，使用 GELU 导数门控和无偏置投影。三帧经首层变成两个时间位置。此实验从头训练，输出写入 outputs/ucf101_uniformer_s_asym_d_cgtd_a_3f_scratch。

在云端 video_classification 目录运行。

```bash
e=exp/uniformer_s_asym_d_cgtd_a_3x32_ucf101_scratch
bash "$e/smoke.sh"
bash "$e/benchmark.sh"
bash "$e/run.sh"
# 可选，默认单独评估第 150 轮，也可追加该版本的权重路径
bash "$e/test.sh"
```

自检预期三条 PASS，检查两时间位置的一致性与交换等变性、前向传播和一次 AdamW 更新。自检和测速共用 tools/check_cgtd.py，依赖原方案 D 的配置。两者均使用随机输入，不需要数据集或权重。

测速默认 batch 1、32，关闭 AMP，可追加 --amp 或 --batch 1 8。两模型各预热 20 次，交替计时 6 轮，取每轮平均耗时的中位数。speedup vs D 大于 1 表示比单独的方案 D 快。结果只包含 GPU 模型前向。
