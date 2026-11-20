# 最小 FR-KD 候选方法实现报告

日期：2026-10-27（Asia/Hong_Kong）。状态：**A2/A3/A4最小损失与模型接入已实现，合成工程验证通过；正式实验未启动。**

本轮唯一工程规格为[论文初稿第3～5节](/home/misaka/workspace/docs/papers/foreground-reliability-kd/论文初稿.md)和[证据与实验缺口](/home/misaka/workspace/docs/papers/foreground-reliability-kd/证据与实验缺口.md)。按当前文件实际内容实现，未回写论文、已有报告或基线。规格文件SHA和10个实际库模块的SHA见[接口契约](/home/misaka/workspace/experiments/E09_foreground_reliability_kd/ultralytics_contract.json)。

## 1 新增文件

所有新增内容仅位于`/home/misaka/workspace/experiments/E09_foreground_reliability_kd/`。

|文件|审查重点|
|---|---|
|[functional.py](/home/misaka/workspace/experiments/E09_foreground_reliability_kd/frkd/functional.py)|数学与坐标实现，独立于数据加载器|
|[model.py](/home/misaka/workspace/experiments/E09_foreground_reliability_kd/frkd/model.py)|原生蒸馏子类、检测监督与KD缩放|
|[trainer.py](/home/misaka/workspace/experiments/E09_foreground_reliability_kd/frkd/trainer.py)|最小单设备Trainer接入及不支持路径的明确拒绝|
|[contract.py](/home/misaka/workspace/experiments/E09_foreground_reliability_kd/frkd/contract.py)、`frkd/__init__.py`|只读版本/源码校验与无启动副作用的包入口|
|[test_functional.py](/home/misaka/workspace/experiments/E09_foreground_reliability_kd/tests/test_functional.py)|29项数学、几何、异常及精度测试|
|[test_model.py](/home/misaka/workspace/experiments/E09_foreground_reliability_kd/tests/test_model.py)|13项真实结构、实际增强、梯度与生命周期测试|
|[test_trainer.py](/home/misaka/workspace/experiments/E09_foreground_reliability_kd/tests/test_trainer.py)|10项纯对象桩接入测试，不建数据管线|
|[verify.py](/home/misaka/workspace/experiments/E09_foreground_reliability_kd/verify.py)|只运行工程测试，输出验证JSON|
|[verification.json](/home/misaka/workspace/experiments/E09_foreground_reliability_kd/verification.json)|本次52项结果、测试ID、环境、源码SHA与保护检查|
|[readonly_weight_smoke.json](/home/misaka/workspace/experiments/E09_foreground_reliability_kd/readonly_weight_smoke.json)|既有权重只读兼容性检查、逐层诊断和权重SHA|
|[README.md](/home/misaka/workspace/experiments/E09_foreground_reliability_kd/README.md)、`ultralytics_contract.json`、本报告|使用说明、工程规格与审查记录|

没有新增正式训练启动脚本、正式run、检测指标、数据缓存或模型权重。

## 2 与论文公式逐项对应

|论文定义|实现位置|实际行为|
|---|---|---|
|式(1)，双分支分类响应|`teacher_classification_scores()`|将两支raw logits转为FP32，分别乘0.5相加，再sigmoid和max-class；不是概率平均；detach|
|式(2)，逐位置误差|`level_loss()`|学生投影输出与detach教师特征先转FP32，再平方、按通道均值；保留学生/投影梯度|
|式(3)，原生稳定项口径|`level_loss()`|`delta=1e-9/C`；全前景支持时A2与实际原生`loss_sl2`数值一致|
|式(4)，增强后GT软支持|`prepare_gt()`、`foreground_weights()`|当前batch归一化xywh→当前输入像素xyxy；与stride网格的连续面积交比；逐GT取max，不栅格取整、不扩框|
|式(5)，定位可靠性|`decode_teacher_boxes()`、`foreground_weights()`|one-to-many的ltrb经原生make_anchors/dist2bbox解码乘stride；只在当前位置有GT支持的对象集合内取最大IoU|
|式(6)，A2/A3|`level_loss()`|A2分子Ma·e，A3分子Maq·e；共用`Z=sum(Ma)`及`Z+delta`，q不进入分母|
|式(7)，背景可选扩展|本轮不实现|最小方案背景系数均0，未混入周围/普通背景模块|
|式(8)，总目标|`ForegroundReliabilityDistillationModel.loss()`|原GT检测损失完整保留；三层KD直接求和乘dis；反传KD再乘B一次，检测项不重复缩放|
|式(9)，A4|`level_loss()`|`rho=Q/Z if Z>0 else 0`，A4按字面`rho.detach()*D_M`计算；rho分母没有delta|

式(6)与式(9)的关键证明保持在实现中：当Z>0，A3有效质量为`Q/(Z+delta)`；A4为`rho*Z/(Z+delta)`，代入rho=Q/Z后相同。Z=0两者均为可微零。数学上相同不要求FP32逐位相同，也不要求空间梯度方向相同。测试同时检验总质量相同和梯度分布不同，避免只验证最终loss标量相近。

A2也计算q用于一致的诊断及接口检查，其损失不依赖q。分类响应的相对分配沿用原机制；本轮只保留定位质量的绝对衰减，不宣称解决全部分类分数校准问题。

## 3 GT与教师框坐标

[GT转换](/home/misaka/workspace/experiments/E09_foreground_reliability_kd/frkd/functional.py:50)只读取本次`batch['img'/'bboxes'/'batch_idx'/'cls']`，不打开图片路径、原始标注或dataset。先按实际W/H还原归一化xywh，再转xyxy、裁边和移除退化框；原batch不修改。测试不仅构造增强后batch，还实际执行安装库的`RandomFlip → LetterBox → Format`，验证翻转和padding后的框被使用，而非原框。

[教师框解码](/home/misaka/workspace/experiments/E09_foreground_reliability_kd/frkd/functional.py:127)读取one-to-many raw boxes和feats，使用原生`make_anchors(...,0.5)`、`dist2bbox(...,xywh=False,dim=-1)`及逐位置stride。它不依赖head可变的xywh/end2end推理模式，不运行NMS或分数过滤，不平均双分支回归。限制reg_max=1；其他回归参数化明确拒绝。测试同时对照原生head解码与独立网格计算。

每层H×W、stride、当前输入H/W及展平位置数量均检查一致。64×64和96×128动态输入测试通过，未硬编码80/40/20。极小框保留正面积覆盖；多框覆盖取max，远处GT不能替当前位置增加q。有限零面积教师框得到IoU0，反向框拒绝。IoU不额外加epsilon，避免改变极小框的几何质量。

## 4 保持的原生机制与工程边界

[模型子类](/home/misaka/workspace/experiments/E09_foreground_reliability_kd/frkd/model.py:21)直接调用原生`DistillationModel.__init__`，不复制或改写投影构造与冻结函数。L16/L19/L22对应P3/P4/P5，L23仅提供教师响应。投影仍是两个带bias的1×1 Conv和中间ReLU，训练专用参数517888；普通双训练头nano仍有2504190参数。

教师eval、requires_grad=False和no_grad前向保持；`.train()`再次冻结教师。测试逐值比较教师参数与BN buffer，确认反传不改变它们，教师梯度为None。学生与投影梯度有限且非零。无球整batch仍有正常检测负样本损失，前景KD为可微0；未改变负图采样。

FP32覆盖权重、解码、IoU、平方误差和归一化在关闭autocast的局部计算，投影继续遵循外层AMP。NaN/Inf、非法索引/类别/形状/权重范围、反向框、FP32算术溢出明确报错，不用`nan_to_num`修补。极端小到FP32几何面积下溢时也报错，避免静默丢掉支持；这不表示任意数学正面积都能超越浮点表示能力。

`last_frkd_stats`为detach诊断，包含每层Z/Q/rho/delta、有效质量、覆盖质量、正支持位置数及loss。前向结束清理hook缓存，不保留训练图。`finalize_student()`移除训练hook并返回普通学生，不改变其参数；应将其视为该包装器的终止使用步骤。

### Trainer接入限制

[FRKDTrainer](/home/misaka/workspace/experiments/E09_foreground_reliability_kd/frkd/trainer.py:25)在原生`set_model_attributes()`之后、freeze/optimizer/EMA之前包装FR-KD，提前执行同一`check_imgsz`保证dummy探测输入合法。原生`isinstance(...,DistillationModel)`识别子类，跳过第二次原生包装。

仅支持单设备、compile=False和非QAT。本轮**不实现完整resume**，明确拒绝resume和KD包装检查点作为初始化，防止8.4.173的原生恢复逻辑重建为普通DistillationModel。普通学生权重只能作为明确的新run初始化。EMA、pickle与strip测试不等于optimizer、GradScaler、随机状态及数据顺序的完整中断恢复验证。

本次没有成功构造真实数据Trainer、调用`_setup_train()`或`train()`；Trainer测试用对象桩检验接入和拒绝路径。普通Trainer构造本身仍有原生数据检查/输出目录副作用，后续需配合独立数据缓存视图和冻结运行编排使用。

## 5 本次测试结果

环境：Python3.10.12、PyTorch2.9.1+cu128、Ultralytics8.4.173、NVIDIA GeForce RTX4060。

**统一验证：52项通过，0失败、0错误、0跳过。** 机器记录见`verification.json`；unittest主体约5.68秒，验证器整体测试计时约5.79秒，不将此计时视为训练或推理性能。

|覆盖内容|证据|
|---|---|
|增强后GT、非方图、禁止读取原标签、batch不变|GT转换测试；实际Flip/LetterBox/Format测试|
|极小框、空GT、多球重叠、远GT、边界与零面积教师框|独立循环几何oracle与特定反例|
|原生解码与展平顺序、双分支logit融合|原生Detect对照＋独立坐标oracle|
|跨batch归一化、native一致、Z接近delta、rho无delta|手算loss与近稳定项边界测试|
|A3/A4同质量、不同梯度；q整体缩放不被抵消|解析控制组测试|
|教师量全部detach、学生及投影正常反传|函数级及真实YOLO结构测试|
|CPU BF16、half平方避免溢出、CUDA FP16|两种设备实际执行，无CUDA跳过|
|GradScaler缩放梯度溢出后跳步、降低scale并恢复|合成1×1投影控制流测试；不掩盖Inf|
|真实YOLO空图检测负监督、原检测项与B缩放不变|捕获原GT损失对比，三variant逐一验证|
|EMA教师移除、验证KD0、包装对象序列化、最终普通学生|真实结构测试；strip输出仅写临时目录|
|原生Trainer接入和不支持模式拒绝|10项对象桩测试，无数据管线|

工程测试中仅有小张量投影的合成optimizer更新；真实YOLO模型测试与以下既有权重检查只做前向/反传，不进行YOLO参数优化，也不保存实验权重。

### 既有权重的额外只读兼容性检查

在CPU上只读加载E01教师与E05原单类init；先后核对SHA。每组使用相同合成随机`[2,3,640,640]`输入、相同合成GT、同一投影初始化种子100，分别完成A2/A3/A4前向反传，optimizer更新数为0。三组损失及学生/投影梯度有限，教师参数和BN逐值不变，源权重字节哈希不变。

A3/A4各层有效质量在FP32舍入误差内相同；该批次诊断公式误差最大约3.73e−9，直接比较两组选中权重质量的差为0。完整Z/Q/rho及来源在`readonly_weight_smoke.json`。其中KD loss仅为合成输入工程数值，不能解释为检测精度、优化收益或正式实验结果。

复核构造条件：`torch.set_num_threads(2)`、`torch.manual_seed(42)`后创建合成图与GT；GT为图0的归一化`[.5,.5,.04,.04]`、图1无GT。加载原权重只在内存转FP32，学生args用`get_cfg(imgsz=640,dis=6,nms=True)`，各组包装前重新置种子100；未调用任何dataset或评估器。

## 6 保护检查与未执行项

对1476个既有源码/配置/模型及规格、库文件执行前后SHA核对，全部未变；对38723个既有数据树文件的size/mtime清单核对，未发现新增缓存、删除或改动。数据树检查是元数据核查，未读取Test图片/label内容，不冒称逐图内容重新哈希。初始用户改动与未跟踪目录保留。

未启动正式训练，未改动安装库、已有实验、数据集、权重或生产配置，未提交或推送Git。没有生成mAP、P/R、无球FPR或任何FR-KD有效性结论。

正式实验前仍需完成：独立数据副本/缓存和运行源快照、A0/A1及同预算配置编排、教师/学生来源核验、成功optimizer更新与AMP跳步记录、完整resume、日志持久化、多seed和冻结评估。当前代码与测试可供审查，正式实验阶段另行使用；不能把本报告视为长训练稳定性、性能验收或论文方法有效性证明。
