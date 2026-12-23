# UniFormer-S 非对称注意力 · 方案 D

Stage 3 的 8 个块用 5 个头，每头 Q/K 16 维，V 64 维。Stage 4 的 3 个块用 8 个头，每头 Q/K 32 维，V 64 维。对应融合 QKV 宽度为 480 和 1024。两个阶段都保留全局注意力。

在云端 video_classification 目录执行，沿用 vis 环境。

```bash
A=exp/uniformer_s_asym_stage3_3x32_ucf101_scratch
D=exp/uniformer_s_asym_d_3x32_ucf101_scratch
bash "$D/smoke.sh"
bash "$D/benchmark.sh"
bash "$D/run.sh"
# 可选，单独评估本实验第 150 轮
bash "$D/test.sh"
```

将命令中的 $D 换成 $A 即可运行方案 A。两套脚本共用 A 目录下的 check.py，推送时请包含两个实验目录。自检检查投影维度、共享权重、前向和反向更新。测速分别与原版比较，默认 batch 1 和 32，支持 --amp。请在同一空闲 GPU 上依次测速。

输出保存在 outputs/ucf101_uniformer_s_asym_d_3f_scratch。两个方案分别从头训练，QKV 维度不同，不能混用权重。比较 A 与 D 时，Stage 3 和 Stage 4 均有变化。
