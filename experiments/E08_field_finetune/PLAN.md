# E08 实验设计

## 问题与假设

E07 在 v1 上完成蒸馏，现以其最佳普通学生模型为起点，用 v2 的球场环境数据适应新域。假设低学习率监督微调可以改善 v2 Val 的检测精度；同时需要后续 v1 Val 检查旧域遗忘。清理后的 v2 Val 仅 98 张、没有无球图，结论范围有限。

## 固定来源

- 初始模型：`models_list/E07_warmstart_distillation.pt`。
- SHA256：`59e3f29ff9386bb688ae46704765ca528f15d9c7d7a8366432e723abb76b09c9`。
- 来源为 E07 run `20261023T035555Z_s42_WarmKD_93e0cf`，第 19 轮最佳，该任务共完成 49 轮。
- 数据：`datasets/v2/dataset.yaml` 引用的 `fielddata`，使用 2026-10-26 按用户要求删除重复图及孤立标注后的 Train2296/Val98；保留样本不重新划分。内容及成员 hash 在新 run 内冻结，清理前的旧 run 已停止并被替代。
- 沿用已有单类 nano 架构、640 输入、batch 8、seed 42、AdamW 和既有增强；one-to-many + NMS 验证。

## 本轮变化

- 训练数据从 v1 切换到 v2；不自动混合 v1。
- 从 E07 已训练好的学生模型初始化，新建优化器；不继承 E07 的 epoch、scaler 或 optimizer。
- 取消教师与蒸馏损失。显式覆盖 checkpoint 继承的 `distill_model` / `dis`。
- 初始学习率从 E07 的 0.001 降至 0.0001；最多 50 轮，patience 15。

这是一次任务适应实验，同时改变数据与训练方式；不能用于证明蒸馏净收益。单 seed、开发集选择的结果也不等于独立测试结论。

## 准备与验收

1. 检查权重来源、类别、架构、双头及独立输出；初始化按原字节复制，不重置分类头。
2. 检查 Train/Val 全图可解码、标签配对、类别/数值/坐标范围，检查内容完全重复与孤立标注；训练准备不读取 Test。数据维护已检查 Test 的哈希、解码及标注格式，并去除 Train 中与 Test 相同的副本，见 v2 清理记录。
3. 为 run 建立独立数据视图、参数、hash、源码及环境记录。
4. 使用正式 Trainer 和同一配方加载模型，首次更新前逐张量核对 E07，检查真实 batch 的有限 loss、梯度和一次实际更新，验证原生 checkpoint 的 epoch/optimizer 恢复。
5. 执行启动 dry-run；状态保持 prepared，正式训练由用户启动。
6. 训练后先保存 best/last SHA，再同口径对照 E07/E08 的 v2 Val；后续补 v1 保持性评估，再决定是否进入最终 Test。

实现复用共享训练参数解析和安装环境的 Trainer/Validator，不另写训练循环或指标实现。正式输出位于独立 `runs/<UTC>_s42_FieldFT_<suffix>/train/`，原始实验和模型保持可追溯。
