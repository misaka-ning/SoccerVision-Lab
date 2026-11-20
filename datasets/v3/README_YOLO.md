# beijing-25_16 YOLO 检测数据集

共 240 张原始图片：训练集 215 张，验证集 25 张，沿用原划分。

```text
beijing-25_16/
  data.yaml
  train/images/  # 215 张原始图片
  train/labels/  # 215 个 YOLO txt
  valid/images/  # 25 张原始图片
  valid/labels/  # 25 个 YOLO txt
  dataset_stats.json
```

类别：`0: ball`（足球）、`1: goalpost`（门柱）、`2: robot`（机器人）。
每行格式为 `class_id x_center y_center width height`，坐标按图片尺寸归一化到 0–1。无目标图片对应空 txt。

转换使用原始 LabelMe 矩形标注，并逐框核对原 COCO 标注；所有原始图片可解码、尺寸正确，标注范围有效。
原始 JSON 和 line_masks 保留在 train/valid 中；visualizations 保留在原位置。240 张可视化图片与 240 张球场线掩码不计入训练样本数，球场线掩码未转换为检测框。
原始 JSON 保留不变，其中图片相对路径仍为转换前路径；原始图片现位于各划分的 images 子目录。

训练使用本目录的 data.yaml。移动数据集后，请修改 data.yaml 的 path 为新的数据集绝对路径。
