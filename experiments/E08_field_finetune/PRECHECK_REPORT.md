# E08 / FieldFT 准备与预检报告

2026-10-26；清理后当前 run：`20261026T103232Z_s42_FieldFT_7322cf`。

**清理后已重新准备完成，状态 `prepared`，真实单批检查通过；本 run 正式训练未启动。** 当前 run 没有正式 `train/` 目录及训练成绩。启动方式见 [README.md](README.md)。

用户随后要求先删除重复图片和孤立标注、不备份。清理前 run `20261026T102233Z_s42_FieldFT_7915b4` 已由用户启动，停止时 CSV 记录了 12 轮；现已停止所有训练/加载进程并标记 `superseded`。新 run 仍从 E07 best 初始化，不使用旧 E08 的中间权重。

## 初始化与配置

- 来源：`models_list/E07_warmstart_distillation.pt`，与 E07 正式 run 的 best.pt SHA 相同。
- SHA256：`59e3f29ff9386bb688ae46704765ca528f15d9c7d7a8366432e723abb76b09c9`。
- 原始 E07 共训练 49 轮，第 19 轮最佳；E08 复制最佳权重并新建优化器、scaler 和 epoch，不延续 E07 优化器。
- 单类别足球 YOLO26n，未融合双头模型参数 2,504,190；CPU FP32 one-to-many 输出为 `[2,5,8400]` 且全部有限。
- 微调配置：640、batch 8、seed 42、AdamW、lr0=0.0001、AMP、余弦下降、warmup 3 轮、最多 50 轮、patience 15；保留既有增强和全模型可训练设置。
- `distill_model=null`、`dis=0.0`；实际 Trainer 中没有教师或投影层。首次更新前逐张量等于 E07，708/708 项载入，没有重置分类头。
- 实际使用 RTX 4060、Torch 2.9.1+cu128、Ultralytics 8.4.173。沿用现有环境和本地 AMP 检查模型，没有下载或升级依赖。

## 数据检查

| 项目 | Train | Val |
| --- | ---: | ---: |
| 配对图片 | 2296 | 98 |
| 足球框 | 2543 | 98 |
| 空标注 / 无球图 | 0 | 0 |
| 独特图片文件内容 | 2296 | 98 |
| 完全相同图片的重复组 | 0 | 0 |
| 没有对应图片的标注 | 0 | 0 |

所有配对图片可完整解码为 RGB；类别、数值有限性、归一化范围、正宽高、框边界和逐图重复框检查通过。原生数据加载器确认 Train2296 / Val98，0 张损坏、0 张缺失标注。

按用户要求永久删除 237 张重复图片、237 份配对标注及 1 份孤立的 `fielddata/labels/train/006389_L.txt`，无备份。Train 内删除 183 张副本，Val 内删除 28 张副本，另删除 Train 中与 Test 相同的 26 张副本。Test 保留 68 张，跨划分优先保留 Test；同划分保留文件名字典序最前的一份及原标注。完整删除清单见 [v2 清理记录](../../datasets/v2/CLEANUP_REPORT.json)，当前成员及内容 hash 已在新 run 中重新冻结。

当前 Train/Val/Test 划分内及划分之间均没有图片文件内容完全重复；没有视频来源或片段分组元数据，不能据此声称场次独立。v2 没有人工审核或场景分类记录，本检查不能代替人工审核。Val 没有无球图，因此不产生无球误报率；无球样本缺失按用户要求暂不处理。本次维护对 Test 做了图片哈希、解码和标注格式校验，没有进行模型 Test 评估；新 run 的训练准备与开发验证仍只加载 Train/Val。

数据清理核对所有 4924 个保留图片/标注文件的内容 hash 与清理前一致。新 run 内建立 4788 个逐文件软链接引用当前 Train/Val；保留图片和标注未重命名或改写。YOLO 的 `train.cache` / `val.cache` 生成在新 run 的 `data/labels/` 下。共享数据选择 `script/config.yaml` 没有切换。

## 真实单批与入口检查

| 检查 | 实际结果 |
| --- | --- |
| 模型与数据装配 | 分类、nano 架构、双训练头、禁用蒸馏、Train/Val 数量及输出目录均通过 |
| 真实 batch | `[8,3,640,640]`，增强后 18 个 GT 框 |
| 实际更新 | 临时 smoke 模型更新 1 次，356 个参数张量发生变化 |
| 梯度 | 366 个梯度张量，成功更新时全部有限且非零梯度存在 |
| AMP | scale 65536 经 4 次原生跳步降至 4096，再成功更新 |
| 原生保存/恢复 | optimizer 状态成功载入，恢复 start_epoch=1，没有执行第二次更新 |
| 独立正式初始化 | `init.pt` SHA 仍与 E07 best.pt 完全相同，未使用 smoke 权重 |
| 输入保护 | 4819 项 hash 核验通过，并核对源目录成员和软链接目标 |
| 启动 dry-run | 通过，共享训练参数解析可接受正式配置；没有启动正式训练 |
| 工程检查 | 9 项针对性测试通过；Python 编译、Shell 语法及本次文件空白检查通过 |
| 状态 | `prepared`、`training_started=false`，没有正式训练进程 |

单批 loss：box 1.159224、cls 1.473154、l1 0.002114。这些数值仅用于检查计算链路，不是验证精度。单批及恢复检查的 Torch 显存 allocated 峰值为 1,243,312,640 字节，不等同于完整训练的显存峰值或稳定性结论。

最初准备过程中的失败迭代及清理前 run 的日志/权重保持原有记录；本次没有为删除的数据创建备份。本机 `LOCAL_READY.json` 只指向清理后通过检查的新 run。

## 交付与后续

正式启动、状态、恢复分别使用同目录下 `start_training.sh`、`status.sh`、`start_training.sh --resume`。这些入口与 E05/E06/E07 共用 GPU 锁，拒绝覆盖已有训练目录，逐轮保存完整 `resume-last.pt`。中断发生在第一轮保存之前时，应另建 run。

当前 run 中已存档 `train.yaml`、`dataset.train-val.yaml`、`run_record.json`、`preflight.json`、`library_contract.json`、`protected_inputs.json`、源码快照、准备与单批日志，以及 `launch_dry_run.json`。清理后的正式训练由用户执行，使用不带 `--resume` 的启动命令；旧 run 的数据指纹已经失效，不能继续使用。

训练完成后，可用 `e08.py validate --device 0` 对 E07/E08 运行同一 v2 Val 对照；原生 P/R 的 max-F1 工作点不同于历史报告的固定 conf=0.45。后续补充 v1 Val 保持性与无球误报检查，再决定最终 Test。当前没有 E08 精度或部署性能结论。
