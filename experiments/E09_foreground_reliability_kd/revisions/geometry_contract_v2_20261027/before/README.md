# E09：最小 FR-KD 实现（A2 / A3 / A4）

这是独立的候选方法实现与工程验证目录，不是已完成精度实验。唯一工程规格是当前[论文初稿第3～5节](/home/misaka/workspace/docs/papers/foreground-reliability-kd/论文初稿.md)及[证据与实验缺口](/home/misaka/workspace/docs/papers/foreground-reliability-kd/证据与实验缺口.md)。两份规格的SHA256和所依赖的Ultralytics 8.4.173实际源码SHA记录在`ultralytics_contract.json`。

本轮不修改安装库、既有实验、数据或权重，不启动正式训练。只实现最小前景方案：背景KD系数均为0，不加入论文中的可选扩展。不能据此宣称FR-KD改善检测性能。

## 文件与实现入口

|文件|职责|
|---|---|
|`frkd/functional.py`|增强后GT转换、双分支分类响应、one-to-many框解码、连续覆盖与关联IoU、A2/A3/A4逐层损失|
|`frkd/model.py`|继承原生`DistillationModel`；复用投影、hook、教师冻结与原GT监督；仅替换KD损失|
|`frkd/contract.py`、`ultralytics_contract.json`|校验实际安装版本与10个依赖模块，不安装、修改或替换库|
|`frkd/trainer.py`|原生DetectionTrainer的最小接入适配，正式实验需另建冻结运行编排|
|`tests/`|独立数值oracle、真实YOLO结构、增强、AMP、梯度及生命周期测试；只用合成输入|
|`IMPLEMENTATION_REPORT.md`|实现边界、公式对应、实测测试结果及后续正式实验条件|
|`verification.json`|本次机器可读验证结果及保护检查摘要|
|`readonly_weight_smoke.json`|已有E01/E05初始化权重在合成640输入上的只读兼容性检查；无检测指标|

## 公式对应

设`e=mean_c((projected_student.float()-teacher.detach().float())**2)`，`a`为双分支logit先平均再sigmoid的分类响应，`M`为增强后GT对特征单元的面积覆盖最大包络，`q`为有GT支持的位置上对应教师框–GT的最大IoU。

```text
Z = sum_batch,position(M * a)
Q = sum_batch,position(M * a * q)
delta = 1e-9 / teacher_channels
A2 = sum(M * a * e) / (Z + delta)
A3 = sum(M * a * q * e) / (Z + delta)
rho = Q / Z if Z > 0 else 0
A4 = rho.detach() * A2
```

`q`不进入A3分母；`rho`不再加一次稳定项。A3和A4的有效权重总量相同，不代表逐位置梯度相同。`Z=0`返回与学生计算图相连的0。三尺度直接求和乘原`dis`，日志记录该值；反传时KD再乘batch大小一次，原检测项不重复乘batch。

A2也计算定位质量用于一致的诊断和接入检查，但其损失不使用`q`。分类响应仅作原有相对位置分配，不声称它获得绝对可靠性衰减。定位质量低或无GT不会削弱原GT检测监督。

## 坐标、精度与异常处理

- 只接受当前前向batch的`img/bboxes/batch_idx/cls`；`bboxes`是经过增强和Format后的归一化xywh，按当前W/H变为输入像素xyxy。不会打开`im_file`、原始txt或dataset文件。
- GT先裁边、移除裁后零面积框；正面积极小框采用连续面积覆盖，不取整、不强行放大。多框支持取max，IoU只在该位置支持的GT之间取max。
- 教师框从raw one-to-many的四方向距离按`make_anchors(...,0.5)`、`dist2bbox(...,xywh=False)`和各位置stride解码。固定`reg_max=1`；不经NMS，不平均双支框，不使用原图坐标。
- 权重、IoU、误差与归一化均FP32计算；教师特征、响应、框及GT权重停止梯度，学生和原生投影保留梯度。投影本身仍遵循外层AMP。
- 对NaN/Inf、非法形状/类别/索引、反向教师框和错误网格明确报错；不使用`nan_to_num`静默掩盖错误。有限零面积教师框允许IoU为0。

## 运行工程测试

从本目录运行（不需要pytest，不读取真实数据、不启动Trainer训练循环）：

```bash
cd /home/misaka/workspace/experiments/E09_foreground_reliability_kd
PYTHONDONTWRITEBYTECODE=1 /home/misaka/.local/share/vision-studio/gpu-runtime/bin/python -B -m unittest discover -s tests -v
```

CUDA可用时运行CUDA AMP用例；不可用时明确skip。CPU bfloat16与FP16输入的FP32累计测试仍运行。测试采用合成batch；真实YOLO26结构从安装的架构YAML随机初始化，不下载权重。任何额外只读权重冒烟验证会在报告中单列，不混作精度实验。

运行`python -B verify.py`可生成机器可读测试结果；它同样只运行工程测试。2026-10-27本次完整验证为52项通过、0失败、0跳过，包含RTX4060上的CUDA用例。可选的`--protected-before`只接收本次会话保存的只读保护快照；常规复跑不需要该临时文件。

## 后续实验使用边界

`ForegroundReliabilityDistillationModel(teacher_model, student_model, variant="A3")`接收已准备好args、同一初始化的普通nano与固定教师。模型工厂本身不启动训练。原生teacher冻结、两层1×1投影及普通学生导出行为保留；不要用原生Trainer直接恢复FR包装检查点，否则可能重建为原生KD。

`FRKDTrainer(..., variant="A3")`把variant作为Python关键字传入，不能塞进原生Ultralytics配置。适配器只支持单设备、`compile=False`及非QAT模式；明确拒绝resume和KD包装权重作为起点，普通学生权重仅可作为新run初始化。完整optimizer/随机状态/中断恢复尚未实现，不能把pickle或EMA测试称为完整续训验证。Trainer的普通构造仍有原生数据集检查和输出目录副作用，本次没有用它建立真实数据训练管线。

正式实验的只读数据副本/缓存视图、配置冻结、源文件快照、互斥锁、优化器更新/AMP跳步计数、多seed、模型选择及评估编排尚需在独立run中准备并验收。本目录没有正式训练启动脚本，也没有改写E05/E06/E07。论文中的A0/A1、背景、PGD、暖启动对照及性能实验不属于本轮实现结果。
