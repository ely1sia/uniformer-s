# UniFormer-S · Stage 3 Global Agent Attention

在 video_classification 目录下，使用原来的单卡 vis 环境。

```bash
bash exp/uniformer_s_agent_stage3_3x32_ucf101_scratch/smoke.sh
bash exp/uniformer_s_agent_stage3_3x32_ucf101_scratch/run.sh
# 可选，默认测试第 150 轮，也可在命令末尾指定权重路径
bash exp/uniformer_s_agent_stage3_3x32_ucf101_scratch/test.sh
```

自检使用随机输入，依次检查基线、八个 Stage 3 块的两次注意力形状、Stage 4 类型、梯度和一次参数更新。预期三条 PASS。自检不读取数据集、不写权重，正式训练时还需确认 batch 32 的显存用量。

模型定义见 slowfast/models/uniformer_agent_stage3.py。每个 Stage 3 块将完整的 Q 特征池化到 2×4×4。32 个 Agent 从全部 392 个位置聚合 V，再由每个位置查询全部 Agent。两次注意力分别使用独立的三维位置偏置。V 经过 3×3×3 深度卷积后加到输出投影前。整个过程没有分窗。Stage 1、2、4 以及分类头沿用 UniFormer-S。

相对原始配置只改变 MODEL.MODEL_NAME 和 OUTPUT_DIR。训练从头开始，结果写入 outputs/ucf101_uniformer_s_agent_stage3_3f_scratch。
