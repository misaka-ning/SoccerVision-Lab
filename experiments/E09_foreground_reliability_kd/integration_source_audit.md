# 短程真实 Train 集成验证的源码审计

日期：2026-10-27（Asia/Hong_Kong）。本文件是只读源码审查及运行边界建议，不是运行结果；本次审查未执行模型前向、GPU 运算、数据加载或训练。实际完成的更新数、异常和文件保护检查须以本轮独立运行记录为准。

本轮边界为从真实 Train 选择64张的隔离副本，A2/A3/A4各完成10次成功 optimizer 更新；不启动100轮正式实验，不运行既有 Val/Test 评估，不改 FR-KD 数学核心或旧记录。本文件只说明如何检验实际原生接口，不能把短程测试当成精度或方法有效性证据。

## 1 已核对的实际接口

安装根目录：`/home/misaka/.local/share/vision-studio/gpu-runtime/lib/python3.10/site-packages/`。

|接口|实际代码位置|结论|
|---|---|---|
|初始化数据与输出目录|`ultralytics/engine/trainer.py:132`的`BaseTrainer.__init__`|构造本身就写运行目录并检查数据；不必调用`.train()`也有这些副作用|
|真实 setup|同文件`:339`，`_setup_train()`|调用`setup_model`、设备搬移、属性/FR包装、冻结、AMP、数据管线、optimizer/scheduler、validator对象、EMA；不直接进入训练循环或检测评估|
|FR包装插入点|同文件`:352`及E09 `frkd/trainer.py:86`|先设置学生args/names，再包装FR；本地适配器提前同口径检查imgsz；原生后续类型检查识别该子类|
|教师冻结保护|同文件`:389`、`:392`|检测到`DistillationModel`后将`teacher_model.`加入冻结名单，不会把冻结教师重新设为可训练|
|原生包装跳过|同文件`:434`|已有FR子类满足`isinstance(..., DistillationModel)`，不会再套原生KD|
|数据管线与预算|同文件`:301`，`_build_train_pipeline()`|即使`val=False`仍创建`test_loader`；`:321`按`nbs/batch`设置accumulate，`:322`据此缩放weight_decay；构造optimizer后初始化scheduler|
|训练模式|同文件`:756`，`_model_train()`|调用模型`.train()`并保持指定冻结层BN为eval；FR继承的`.train()`重新冻结教师|
|原生更新函数|同文件`:905`，`optimizer_step()`|依次unscale、clip(max_norm=10)、scaler.step、scaler.update、zero_grad；之后无条件调用EMA.update（若EMA存在）|
|实际优化器|同文件`:1151`，`build_optimizer()`|`auto`会按估计iterations更换优化器/lr；CUDA的Adam/AdamW在构造器启用`fused=True`|
|EMA|`ultralytics/utils/torch_utils.py:843`、`:859`|deepcopy后移除teacher，更新学生/投影；`updates`统计EMA.update调用次数，不天然等于成功optimizer更新数|
|原生保存|`ultralytics/engine/trainer.py:764`，`save_model()`|保存EMA的半精度副本、optimizer半精度state、scaler和args；不是本次完整可恢复训练的证明|
|原生恢复风险|同文件`:889`|对`DistillationModel`权重重建原生类；E09适配器明确拒绝resume/KD包装初始化，保持fail closed|

E09的`frkd/model.py`继续由原生构造教师、投影与hook；`loss()`直接接收`preprocess_batch()`返回的增强后batch，完整保留GT检测监督。A2/A3/A4的公式、FP32稳定项、原KD的B缩放及定位分支均不需要为本轮改变。

## 2 数据隔离与评估边界

1. 隔离64张Train图像及其labels，真实复制到E09输出区域；保存原Train成员、源路径、图像/label字节SHA和选择规则。数据YAML的`train`与作为构造占位的`val`均只指这份Train副本，并清楚记录它不是验证集。不要让`val`或`test`指向真实Val/Test。
2. `cache=False`只关闭相应图像cache选项，**不保证不生成标签cache**。`YOLODataset.get_labels()`在`ultralytics/data/dataset.py:301`由label父目录构造`.cache`路径。不得以指回原labels目录的符号链接替代隔离副本；标签扫描/cache只能写入E09。
3. 使用显式batch（避免auto-batch额外探测）、`workers=0`、`cache=False`、`plots=False`、`val=False`。数据预处理仍使用真实原生增强和Format；不能用读取原txt的替代框进入KD。
4. 原生`check_det_dataset()`在`ultralytics/data/utils.py:813`还调用`check_font()`。如环境缺少字体，应在本次进程局部替换该导入绑定以避免无关下载/全局写入，并记录替换范围；不能改安装库文件。
5. 只调用真实`FRKDTrainer._setup_train()`，不用`.train()`/`_do_train()`。后者在`trainer.py:649`即使`val=False`也会因final_epoch/stopper/stop触发validate，结束时`:697`还调用final_eval。`val=False`本身不足以满足本轮禁止评估的边界。

`test_loader`和validator**对象构造**可作为真实setup接口验证的一部分，但没有执行validator或生成P/R/mAP；报告须区分二者。

## 3 AMP 检查必须局部替代并保存证据

原生`ultralytics/utils/checks.py:1004`的`check_amp()`使用资产图`bus.jpg`，并在`:1061`查找/下载`WEIGHTS_DIR/yolo26n.pt`后比较FP32与AMP的检测结果。它不是对当前FR教师/学生直接进行检查；不能让这次受控集成因检查下载额外权重或写全局目录。

`_setup_train()`使用的是`ultralytics.engine.trainer`模块导入绑定的`check_amp`。因此建议以`unittest.mock.patch`或等价上下文管理器，只在本进程setup区间替代 **`ultralytics.engine.trainer.check_amp`**；只替代`ultralytics.utils.checks.check_amp`不会改变已导入的绑定。离开上下文必须恢复。

替代函数应使用本地已固定教师/学生、明确输入及FP32/FP16对照，记录：模型来源SHA、设备/输入尺寸、容差、误差、输出有限性、pass/fail及检查前后模式/状态恢复情况。它不应只是无验证地`return True`。为避免预检改变正式短loop起点，应eval/no_grad并恢复模式，或使用独立模型副本；不更新BN、optimizer和EMA。

该本地工程预检与原生bus检测结果检查的输入和比较对象不同，必须命名“本地AMP预检/替代检查”，不能声称原生AMP检查已原样执行。随后真实FP16前反传、GradScaler成功/跳步和状态检查才是本次本地训练路径的直接证据。

## 4 成功更新、跳步与原生时钟计数

### 4.1 不能把step函数调用数当成成功更新数

当前PyTorch的`torch/amp/grad_scaler.py:403`检查`optimizer._step_supports_amp_scaling`。对fused AdamW，它把`found_inf`传入optimizer，仍会调用Python层`optimizer.step()`；实际fused kernel据该值跳过参数更新。`torch/optim/adam.py:861`至`:881`还会据found_inf回退对应state step。

因此以下证据单独都不充分：

- `scaler.step()`的返回值（正常AdamW.step也返回None）。
- optimizer的step pre/post hook次数（fused AMP即使跳步仍经过Python step）。
- 调用原生`optimizer_step()`的次数。
- `ema.updates`（原生函数在跳步后也更新EMA）。

在**单optimizer、启用GradScaler、不手工调用update(new_scale=...)**的本轮条件下，记录`scale_before`，执行step与update后读取`scale_after`：`after < before`为overflow跳步；`after >= before`为成功（包含增长周期提高scale）。同一次尝试只update一次；要求scale有限且为正。用有梯度参数的AdamW `state['step']`实际增量交叉核对，跳步不增加，成功增加1。保存学生/投影参数实际变化及梯度证据，但不要要求每一个参数每次都数值改变。

### 4.2 推荐的受控短loop

使用真实原生setup产生的model、dataloader、optimizer、GradScaler与EMA，短loop显式执行：

```text
attempt += 1
batch = trainer.preprocess_batch(next(native_train_iterator))
with CUDA FP16 autocast:
    loss_vector, loss_items = trainer.model(batch)
    loss = loss_vector.sum()
trainer.scaler.scale(loss).backward()
trainer.scaler.unscale_(trainer.optimizer)
记录未缩放梯度是否有限与范数
按原生 max_norm=10 执行梯度裁剪，记录裁剪前后信息
scale_before = trainer.scaler.get_scale()
trainer.scaler.step(trainer.optimizer)
trainer.scaler.update()
scale_after = trainer.scaler.get_scale()
以scale变化及AdamW state.step增量判定successful/skip
if successful:
    success += 1
    trainer.ema.update(trainer.model)
trainer.optimizer.zero_grad()
记录attempt、success、skip、EMA计数、loss、lr、scale及FR逐层统计
到10个success停止；另设有限attempt上限，达到上限则保留失败记录并停止
```

遇到真实scaled梯度overflow，应保留失败尝试并让GradScaler降scale；不得使用`nan_to_num`修复梯度后声称一次正常更新。FR数学核心对非有限输入/特征/损失的异常应原样终止并保存失败信息。

这条“仅成功时更新EMA”的短loop与原生`optimizer_step()`的**EMA门控行为不同**，须明确标为受控集成loop，不能称完全复现原生训练循环。如果改为直接调用原生`optimizer_step()`，应据实分别记录attempt、successful、skipped和EMA.update次数；EMA计数应等于调用尝试数，而不是成功数。

### 4.3 其他时钟与公平起点

- 原生`last_opt_step`在`trainer.py:600`随调用attempt前进，即使AMP跳步也前进。
- 原生epoch scheduler在`:498`按epoch执行，不跟随成功optimizer更新次数。warmup按`:518`的`ni=i+nb*epoch`和batch进度，accumulate还可能随warmup变化。
- 如果受控loop每batch做一次step，应显式设置`nbs=batch`使accumulate=1，并记录weight_decay实际值；建议固定优化器名称而非`auto`、关闭warmup，清楚声明这是短程工程设置。不能沿用accumulate=32的setup数值却忽略累计规则而称原生预算等价。
- 原生criterion的`.update()`在`:638`按完整epoch执行；10次更新结束不自动等于完成一个epoch。本轮不应人为伪造已完成epoch、100轮训练轨迹或原生续训状态。
- 三variant使用相同学生/教师权重、投影初始化、种子、数据成员及增强配置；若跳步次数不同，成功更新预算相同也不自动保证尝试次数、已见增强样本相同。保存每次尝试的数据标识与增强后GT摘要以便核对。

## 5 保存与结束处理

原生`save_model()`有三项需要保留的解释边界：

1. 它保存的是EMA半精度副本，optimizer状态也压成半精度；保存前会修复EMA非有限张量并对序列化副本调用`nan_to_num_`。故“文件保存成功”不能作为数值完全正常的证据。先检查live model、projector、EMA和optimizer状态全部有限，再保存。
2. 原生`best_fitness == fitness`决定是否写`best.pt`。无验证时二者初始都可能为None，仍会写出文件；该文件不能称验证最优模型，也不能用于模型选择结论。
3. 原生epoch字段按完整epoch语义使用。本轮应另存明确命名的工程快照/元数据，包含partial epoch、attempt/success/skip/EMA计数、学生与投影、optimizer/scaler以及本地配置；即便原生保存字段可读，也不能称已验证完整resume。E09当前适配器仍明确拒绝resume。

移除投影/教师的工程导出使用学生副本或在验证结束后调用`finalize_student()`；不要在仍需继续反传的包装器上提前移除hook。关闭loader工作线程/句柄、恢复本次进程局部patch，并核对库源码、原数据/权重/旧记录保护清单。所有新输出应在E09，未运行Val/Test评估。

## 6 本次读取源码的SHA256

```text
ultralytics/engine/trainer.py
d56b0c47caf419e3be7dbf1d584cf3d315a59253fcfd465b0bb1c0df2f4106e7
ultralytics/utils/checks.py
63bbc459f4ab25fd09146466fd3d6dfb0c6db9c81de790d3ddec9b231530a61f
ultralytics/utils/torch_utils.py
148974b9e5e21d58c5385da148d95ab5d2569b5a8d3bef0f632f7c86c1c0d9ce
torch/amp/grad_scaler.py
deff13451cba2fe82da0110f11fce326a0d32c7567ce7b085547e465dd26d521
torch/optim/adam.py
b099132d262d6cb16eefa48ab4bae789a0655cafb8571e421ef4fe3d2ff7c34c
```

以上结论来自当前本地源码与E09类接口，不依赖在线最新版本推测。本文件不修改`ultralytics_contract.json`或已有实现报告；运行中发生的真实差异应记录到本轮集成报告。
