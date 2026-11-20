# E08 / FieldFT：E07 模型在 v2 球场数据上微调

目标是让 E07 的单类 YOLO26n 适应 v2 球场环境。使用 E07 第 19 轮最佳模型，新建优化器和 epoch 计数，做普通监督微调。正式训练由用户执行，准备与单批检查见 [PRECHECK_REPORT.md](PRECHECK_REPORT.md)。

| 项目 | 设置 |
| --- | --- |
| 初始化 | `models_list/E07_warmstart_distillation.pt`，与 E07 正式 best.pt 字节一致 |
| SHA256 | `59e3f29ff9386bb688ae46704765ca528f15d9c7d7a8366432e723abb76b09c9` |
| 数据 | 清理后的 `datasets/v2/fielddata`，Train 2296 张 / Val 98 张 |
| 类别与模型 | `0 = football`，保留 nano 架构、现有分类头和双训练分支 |
| 微调 | 640、batch 8、seed 42、AdamW、AMP，所有可训练层参与 |
| 学习率与预算 | `lr0=0.0001`、余弦下降、3 轮 warmup、最多 50 轮、patience 15 |
| 蒸馏 | `distill_model: null`、`dis: 0.0`，显式清除 E07 继承参数 |
| 验证分支 | one-to-many + 外部 NMS；IoU 0.7、max_det 300 |
| 运行环境 | 现有 GPU Python，Ultralytics 8.4.173 / Torch 2.9.1，不安装新依赖 |

## 直接启动

在任意目录执行：

```bash
bash /home/misaka/workspace/experiments/E08_field_finetune/start_training.sh
```

命令预检通过后提交后台进程，并打印日志位置。一次性查看进度：

```bash
bash /home/misaka/workspace/experiments/E08_field_finetune/status.sh
```

只有 `状态：trained` 表示正式训练正常完成；提交成功、进程退出或单批检查通过不表示完成。GPU 与 E05/E06/E07 共享互斥锁，已有 GPU 计算进程时退出，不自动排队。

中断后，已有每轮保存的完整恢复副本时执行：

```bash
bash /home/misaka/workspace/experiments/E08_field_finetune/start_training.sh --resume
```

恢复使用本 E08 run 的 `train/weights/resume-last.pt`，保留 optimizer、scaler 和 epoch；不能拿 E07 的 checkpoint 当 E08 续训。若第一轮保存前中断，需另建 run。已有 `train/` 不覆盖、不自动建立 `train2`。

2026-10-26 数据清理前的 run `20261026T102233Z_s42_FieldFT_7915b4` 已停止并标记为 `superseded`，其 CSV 记录了 12 轮。当前入口指向清理后重新准备的 run，从原始 E07 best 开始；不要使用旧 run 的权重续训清理后的数据。

## 数据与结果解释

- 每次准备冻结图片、标注、来源 YAML、成员名单、源码和关键库文件 hash；启动前后核对，源数据有变更时需另建 run。
- run 内 `data/` 用逐文件软链接引用原图和标注，YOLO 缓存写在 run 内。
- 按用户要求删除了 237 张内容完全相同的重复图及其配对标注、1 份孤立标注，无备份。Train 删除 183 张内部副本及 26 张与 Test 重复的副本，Val 删除 28 张副本；Test 68 张保留。详情见 [v2 清理说明](../../datasets/v2/README.md)及[删除清单](../../datasets/v2/CLEANUP_REPORT.json)。当前三个划分内及划分之间均无图片文件内容完全重复；这不代表已验证视频片段或场次独立。
- 当前 Train/Val 共 2394 张均有球，没有无球样本，按用户要求暂不补充。v2 未提供人工审核记录或 Small/Occluded/Blurred 场景元数据；格式校验不等同于人工审核。当前 Val 不支持无球误报率及分场景结论。
- 数据清理对 Test 做了哈希、解码和标注格式检查，没有运行模型 Test 评估。E08 的训练准备和开发评估只加载 Train/Val，运行用 YAML 不含 Test。全局 `script/config.yaml` 仍由原有工具管理，E08 直接使用自己的 v2 视图。

完成后在同一 v2 Val 上对比 E07 与 E08：

```bash
/home/misaka/.local/share/vision-studio/gpu-runtime/bin/python \
  /home/misaka/workspace/experiments/E08_field_finetune/e08.py validate --device 0
```

调用现有原生 Validator，保存两模型结果和 `val_compare_*/comparison.json`。AP 候选阈值为 0.001；其 P/R 是原生 max-F1 工作点，不能直接与 E07 历史报告中固定 conf=0.45 的 P/R 比较。E07/E08 在同一新 Val 上的差值才可用于判断本轮球场适应效果，不能把 v1/v2 的 AP 变化解释为模型提升。

后续还需在 v1 Val 同口径检查旧域精度和无球误报，判断是否遗忘；本轮训练完成前没有 E08 精度结论。Test 留待最终候选冻结后再评估。

## 重新准备一个独立 run

当前准备好的 run 由本机 `LOCAL_READY.json` 指向。更改配方或数据后，执行以下命令生成新 run、检查并验证启动参数：

```bash
PY=/home/misaka/.local/share/vision-studio/gpu-runtime/bin/python
E08=/home/misaka/workspace/experiments/E08_field_finetune/e08.py
"$PY" "$E08" prepare
"$PY" "$E08" smoke
"$PY" "$E08" train --dry-run
```

`smoke` 仅在隔离目录对一个真实 Train batch 完成一次更新并检查保存/恢复，正式 `init.pt` 仍为原始 E07 best。`prepare` 不启动训练。设计依据见 [PLAN.md](PLAN.md)，实际参数源为 [train.template.yaml](train.template.yaml)。
