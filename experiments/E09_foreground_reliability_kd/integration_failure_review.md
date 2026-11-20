# 真实 Train 短程集成失败的独立审查

日期：2026-10-27（Asia/Hong_Kong）。结论：**NOT READY——当前实现未通过真实增强训练batch的首次FR-KD前向，不能进入正式实验。**

本文件只读审查运行产物、E09核心实现和当前安装库，不执行训练、不重跑模型、不修改核心代码。核心审核对象为`runs/integration_20261027T075437Z`；前两次AMP预检失败不是该最终运行的成功训练证据。

## 1 运行证据与完成状态

总记录：[integration_results.json](/home/misaka/workspace/experiments/E09_foreground_reliability_kd/integration_results.json)。三组局部证据均位于`/home/misaka/workspace/experiments/E09_foreground_reliability_kd/runs/integration_20261027T075437Z/{A2,A3,A4}/`。

|项目|A2|A3|A4|可得结论|
|---|---:|---:|---:|---|
|局部运行status|failed|failed|failed|三组均失败|
|完成micro_batches|0|0|0|没有完成一次前向及反传；不表示没有加载真实batch或开始前向|
|backwards|0|0|0|本轮真实batch反传未发生|
|optimizer_attempts|0|0|0|没有调用短loop中的optimizer/scaler更新|
|successful_updates|0|0|0|均未达到10次成功更新目标|
|amp_skips|0|0|0|跳步控制流尚未执行，不能据此称未出现AMP数值问题|
|局部post-NMS AMP预检|通过|通过|通过|仅有下节限定范围的预检证据|
|有效optimizer配置文件|存在|存在|存在|证明真实setup构建了optimizer配置，不能证明optimizer更新成功|

三组`failure.json`与`progress.json`的上述计数完全一致，且均为：

```text
integration_run.py:336 -> model(batch)
frkd/model.py:74 -> decode_teacher_boxes(many, teacher_head)
frkd/functional.py:160
ValueError: teacher decoding produced reversed xyxy boxes
```

有效optimizer记录均为fused AdamW，lr=0.001、betas=(0.937,0.999)、weight组decay=0.0005、BN/bias组decay=0，accumulate=8。这些是**构建后的配置**，不是已执行更新的证据。GradScaler step/skip、梯度裁剪、AdamW state.step增长和EMA成功门控均未在此真实数据运行中得到验证。

三份`initialization.json`保存的student/projector/teacher state哈希逐项相同。因此可以确认保存时的模型初始化一致。不能进一步声称增强后训练输入已经逐tensor哈希匹配：A2失败未返回成功result，runner的`reference`仍为None，A3/A4未执行成功reference前缀比较；`batches.jsonl`、`first_batch_gate.json`未生成。增强后batch的跨组一致性尚无本轮落盘证据。

## 2 根因：全稠密框的几何有效性假设过强

### 2.1 原生reg_max=1不保证所有稠密框几何有效

当前安装的`ultralytics/nn/modules/head.py:123`使用末端普通`Conv2d`产生回归输出，`:139`在`reg_max=1`时将DFL设置为`nn.Identity()`，没有softmax分布期望、softplus或非负裁剪。`ultralytics/utils/loss.py:403`的`bbox_decode()`仅在`use_dfl`时做softmax期望，reg_max=1直接将回归值传给`dist2bbox()`。

`ultralytics/utils/tal.py:457`的原生解码为：设anchor为$(a_x,a_y)$、输出为$(l,t,r,b)$、stride为$s>0$，则

$$
(x_1,y_1,x_2,y_2)
=s(a_x-l,\ a_y-t,\ a_x+r,\ a_y+b).
$$

因此宽度为$s(l+r)$、高度为$s(t+b)$。网络可以产生有限的负回归值；单个距离负数不必造成反向框，但$l+r<0$或$t+b<0$时，解码框会反向。它是几何上不能直接用于普通IoU的预测，不是NaN/Inf，也不意味着解码公式写错。原生回归参数化没有承诺每个背景/低分稠密位置的预测框都满足$x_2\ge x_1,y_2\ge y_1$。

### 2.2 当前核心在GT支持筛选之前拒绝任意一个反向框

[functional.py](/home/misaka/workspace/experiments/E09_foreground_reliability_kd/frkd/functional.py:154)正确调用`make_anchors(...,0.5)`、`dist2bbox(...,xywh=False)`并乘stride；紧接着`:159`对整个`B×A`稠密位置使用`.any()`检查反向框，一个位置即可使整batch报错。

这个检查发生在`foreground_weights()`构造GT支持M之前，也发生在任何按GT支持位置计算q之前。它没有区分反向框是否位于M>0、是否具有较高分类响应或是否会进入最终检测结果。**严格全稠密几何断言与当前reg_max=1的真实输出范围不兼容**，是本轮共同阻断点。

错误路径先经过raw张量有限性及decoded有限性检查，再在反向框检查抛异常，支持将本次直接错误归类为几何断言。没有证据将其归为GradScaler overflow、归一化错误、数据标签错误或教师权重损坏。

尚缺失：反向框数量、具体层/位置、分类响应、与M>0的交集、对应GT及同一增强batch在FP32下的情况。因此不能断言“只有背景框反向”，也不能断言“AMP制造了反向框”。需要补充观察后再定位其空间和精度分布。

## 3 A2也被不必要的q依赖阻断

论文A2的数学损失只需要M、a、特征误差和Z；q不参与A2分子或分母。但当前[model.py:74](/home/misaka/workspace/experiments/E09_foreground_reliability_kd/frkd/model.py:74)在所有variant中无条件解码教师框，`:93`无条件计算定位质量，然后才将variant传给`level_loss()`。

于是A2虽然损失数学上不依赖q，工程执行仍必须通过与A3/A4相同的全稠密框几何断言。三组相同错误正符合这条公共路径。不能把A2失败解释为GT掩码公式无效；本轮尚未成功计算任何一组逐层FR-KD损失。

另外，`foreground_weights()`本身也拒绝全局反向框。后续仅删除`decode_teacher_boxes()`的一处raise并不能形成完整一致的修复方案；需要统一定义无效几何预测与质量q的处理契约。

## 4 AMP预检的实际边界

三组`amp_preflight.json`内容一致：使用同两张Train副本、640输入、conf=0.25、NMS IoU=0.7，FP32/FP16结果比较采用atol=0.5、rtol=1e-5。

|对象|FP32检测数|FP16检测数|post-NMS最大绝对差|稠密坐标最大绝对差|
|---|---|---|---:|---:|
|学生|[0,0]|[0,0]|缺测/null|7.68133544921875|
|教师|[1,1]|[1,1]|0.01849365234375|4.260986328125|

教师有非空结果通过局部post-NMS比较。学生的通过来自空结果形状一致以及空集合allclose，不能解释为学生非空检测框在两种精度下已完成误差验证；其`detection_max_abs=null`必须保留为缺测，不能填0。

这是本地模型/Train图像上的替代预检，不是原生bus/COCO权重检查原样执行，也不检验全部稠密回归几何。post-NMS结果可以接近而低分稠密框存在较大差异或反向几何，两者并不矛盾。本次最终预检的上述原始差值不能用早期失败尝试的约2.34px差值替代。

AMP预检通过后，真实增强batch在FR质量解码阶段失败；不能据此宣称FP16训练前反传或GradScaler成功更新已通过，更不能宣称关闭AMP已被证实能解决问题。

## 5 必须保持为缺测的验收项

最终运行目录未出现完成批次日志、逐层质量诊断图、优化器尝试日志、生命周期产物或工程checkpoint。以下项目均**未完成/缺测**：

- 真实增强训练batch的逐层Z/Q/rho、A3/A4有效权重总量、按目标尺寸统计及高分类低定位响应分布。
- 真实数据GT检测梯度/KD梯度、投影梯度、AMP跳步恢复、成功optimizer更新与累计8的实际执行。
- 训练更新后教师完整性终检、学生/投影参数变化与EMA更新验证；构造EMA对象不等于完成EMA生命周期验收。
- 真实无球batch负监督检查、EMA损失KD为0的后续检查、工程checkpoint保存/重载及普通学生导出一致性。
- crossvariant增强后输入哈希前缀、完成更新的耗时/显存统计，以及任何检测精度指标。

先前52项合成工程测试及既有权重合成输入检查仍是各自范围的历史证据，不能替代本次真实增强batch验收。`amp_skips=0`、异常计数=0等初始化计数也不能当成该项已测量为零。`integration_source_audit.md`给出的安全loop与保存建议属于方案，不是执行成功的证据。

0次optimizer更新并不自动证明学生的所有状态未变：失败前学生训练前向已经发生，BN缓冲可在前向更新。没有本轮失败后状态快照时，不得把“无optimizer更新”升级为“全部内存模型状态完全不变”。磁盘源文件是否保持不变应另依据保护清单报告。

## 6 最小后续修复方向（仅建议，未实施）

1. 先保存或可重复重建失败的增强后batch及对应raw输出，在不训练的条件下核对原生与本地解码、反向位置数量/层、M支持交集、分类响应及FP32/FP16差异。先形成真实反例，再决定几何无效预测的处理政策。
2. 明确区分非有限数值错误与有限但几何无效的教师预测。可研究的最小政策是保留raw解码，按位置记录validity，有限反向/零面积预测的定位可靠性置0，同时保留异常计数和支持内外分布。不能以交换坐标、abs宽高或擅自增加正下限来伪造一个有效教师框。该政策需更新工程规格并单独验证，本轮没有实施。
3. 使A2损失真正仅依赖GT支持和分类响应；q仅作可缺测诊断，不让未使用的定位质量阻断A2。A3/A4共享完全相同的q与validity定义，维持式(6)分母不含q、式(9)rho=Q/Z及相同有效权重总量。
4. 增加针对真实反例的测试：无效框仅在M外、无效框在M内、多框重叠、空GT、有限负距离但有效框、有限反向框、非有限框、FP32/AMP，以及A2不依赖q和A3/A4质量守恒。严格保留非有限数值的失败行为。
5. 修复与规格核对后，先验收同一真实增强batch的前向及反传，再重新执行有界10次成功更新；保存失败尝试。未达到目标前维持NOT READY，不启动正式100轮或Val/Test评估，不改旧失败记录，也不声称FR-KD有效。

上述是后续研究与工程建议，不是已完成修复。本次独立审查只新增本文件。
