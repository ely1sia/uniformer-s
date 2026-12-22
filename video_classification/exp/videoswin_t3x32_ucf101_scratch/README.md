# Video Swin-T · UCF101 Split 1

在云端的 video_classification 目录下执行，沿用 UniFormer 的 vis 环境和数据路径。

```bash
cd /root/data/ucf101/UniFormer/video_classification
bash exp/videoswin_t3x32_ucf101_scratch/smoke.sh
```

预期看到三条 PASS。脚本用单张 GPU 和一条随机 RGB 视频检查两套配置、输入打包、模型构建、前向输出，以及 Swin 的反向传播和一次 AdamW 更新。它不会读取数据集或保存权重，也不验证完整 batch 的显存用量。

## 训练与评估

```bash
bash exp/videoswin_t3x32_ucf101_scratch/run.sh
# 可选：单独评估第 150 轮，也可把其他 checkpoint 路径作为第一个参数。
bash exp/videoswin_t3x32_ucf101_scratch/test.sh
```

训练从头开始，结束后自动测试。输出目录为 outputs/ucf101_videoswin_t_3f_scratch。另行执行 test.sh 的结果写入带 _test 后缀的目录。首次训练时确认日志中的模型名称、UCF101 数据路径、首批损失和显存占用。显存不足时可先在 run.sh 命令末尾追加 MODEL.USE_CHECKPOINT True 以保持 batch size 不变。

## 模型来源

基于[官方骨干](https://github.com/SwinTransformer/Video-Swin-Transformer/blob/master/mmaction/models/backbones/swin_transformer.py)和[Tiny 配置](https://github.com/SwinTransformer/Video-Swin-Transformer/blob/master/configs/recognition/swin/swin_tiny_patch244_window877_kinetics400_1k.py)，保留 2×4×4 patch、8×7×7 窗口和分类头 dropout 0.5。官方补零逻辑将三帧补到四帧，随后得到两个时间位置。使用 101 类分类头，不加载预训练权重。数据采样、增强、训练计划和评估视角沿用 UniFormer-S 实验。
