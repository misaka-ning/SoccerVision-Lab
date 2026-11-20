# E09 几何契约修复后的真实短程训练复验

2026-10-27。结论：**CONDITIONALLY READY**。A2、A3、A4全部完成真实Train数据上的10次成功optimizer更新，72项测试、存档真实batch回放和训练产物核验通过。核心几何、前反传和短程训练阻塞已解决；**完整Resume、正式A0/A1编排与长程训练保护尚未验收，不能直接启动100 Epoch正式实验**。本轮没有Val/Test精度评估，没有方法有效性或新颖性结论。

本报告为新版本记录，旧`INTEGRATION_REPORT.md`、`integration_results.json`、`FORMAL_EXPERIMENT_READINESS.md`及所有旧失败目录保持原样。最终运行是`runs/geometry_retest_20261027T093447Z`，机器结果为`integration_retest_results.json`，冻结配置为`integration_retest_config.yaml`及run内同名配置快照。

## 1 修改内容及数学边界

先写`GEOMETRY_CONTRACT_FIX_REPORT.md`的处理规则，再修改E09独立代码；安装的Ultralytics 8.4.173、原生teacher/head/投影、历史实验、原始图片/标签/划分/权重和论文均不修改。实际原生head的reg_max=1采用Identity，raw距离没有每位置正面积保证。

- 解码仍是one-to-many、`make_anchors(...,.5)`、`dist2bbox(...,xywh=False)`、实际stride、FP32与原坐标。有限反向坐标完整保留，未交换端点、ReLU/clamp距离、裁正预测框或使用NMS结果。
- 有限反向框与有序零面积框的定位质量为0；合法正面积框仍按原式(5)在支持该位置的GT中取max IoU。它是无效几何的定义域补充，不新增可靠性下限、尺度补偿或研究损失。
- 无效支持位置仍保留M、a及Z。式(6)的q不入分母，delta仍为1e-9/C；式(9)仍rho=Q/Z，rho分母没有delta。背景KD系数仍为0，原GT检测监督完整保留，KD仅按B缩放一次。
- 默认A2只依赖M/a/e/Z，不解码框或计算IoU；可选定位诊断不改变A2损失。A2损失路径未算的Q/rho为null，统一外部教师诊断另有明确标记，不混作A2使用了q。
- NaN/Inf、FP32溢出、输入/GT/head布局、grid/stride/坐标平面异常继续fail closed。反向框位置、支持交集、Ma质量及分类响应另外记录，不能静默删除。

完整改动及SHA见`revisions/geometry_contract_v2_20261027/change_manifest_final.json`，旧版源码与测试保存在同目录`before/`。

|源码/入口|本轮变化|
|---|---|
|`frkd/functional.py`、`frkd/model.py`|原框保留、反向/零面积q0、M-only/A2定位解耦、统计；原总损失和冻结继承不变|
|`integration_diagnostics.py`|无效几何统计、单GT与执行global q分开、增强d640、原端点可视化|
|`integration_run.py`|前向前持久化、真实步/overflow、普通计时函数、分量梯度/EMA/保存核验、失败非零退出与新目录|
|`tests/test_functional.py`、`tests/test_model.py`|原覆盖保留，适配新契约并加3项模型解耦检查|
|`tests/test_geometry_contract.py`|新增17项独立oracle与真实反例回归|
|`integration_replay.py`、revision下各审计/分析脚本|存档batch回放、CPU状态核验、位置审计及分布分析；不启动正式实验|

## 2 回归及真实失败batch回放

完整unittest为**72通过、0失败、0错误、0跳过**，55.328秒。旧52个测试ID全部保留，新增20项；旧“拒绝有限反向框”的预期改为新q0契约覆盖，其他非法输入覆盖保留。独立Python数值oracle验证背景反向无影响、支持反向q0且不删除Z、零面积、重叠框、极小/边界/空GT、NaN/Inf、stride/layout、A2质量解耦、A3/A4同质量及CUDA AMP。记录：revision下`unittest.log`与`unit_test_summary.json`。

使用原`runs/failure_diagnostics_20261027T081514Z/reconstructed_batch.pt`的**实际存档增强输入**，不是再次猜测首batch。三组同一初始state、冻结教师、完整AMP前向及未缩放反传通过，学生/投影梯度均有限非零，教师参数和BN state逐值未变；此阶段optimizer更新0。教师FP32和AMP解码分别与各自存档逐值相同，最大差均0，P5第386位置的负宽原坐标仍在。A3/A4逐层有效质量相同（允许FP32舍入）。详见`integration_replay_results.json`和`runs/geometry_replay_20261027T093104Z/`。

## 3 实际配置、数据与公平性

复用原Train64独立物理副本及`train_subset_manifest.json`：48有球、16无球，左右目各32，50原始框。使用真实原生Mosaic、LetterBox、Format等增强后的GT；不读取原始Val/Test图片/标签。setup所需val loader仍指同一Train副本，仅构造，未调用validator或正式评估。cache及negative-probe缓存均在E09内。

学生为E05/E06共用单类`init.pt`（SHA `c3da7bd3f2ef6107640c36e8fb34dcef304b195f3115b958612cef711e062710`），教师为E01（SHA `285c198aff043fe7e7486515dbdc1a2cc02db5daf9a0f55f8ce3c6cabf2743ac`）。三组初始student/teacher/projector state哈希相同。

RTX4060、Python3.10.12、PyTorch2.9.1+cu128、Ultralytics8.4.173；seed42、640、batch8、workers0、nbs64/累计8、fused AdamW(lr=.001,betas=.937/.999,eps=1e-8,weight_decay=.0005)。HSV=.015/.7/.4、translate=.1、scale=.5、fliplr=.5、mosaic=1，其余配方与前轮集成一致。固定LR、warmup0、cos_lrFalse、close_mosaic0，setup的epochs20仅为构造占位；没有epoch训练循环、早停或模型选择。EMA只在成功更新后执行，与原生无条件attempt后EMA不同，这一受控规则三组一致。

每次前向前落盘`inputs/micro_NNN.json`，含原始/归一化batch SHA、四项tensor SHA、来源、shape及增强GT；首个增强batch另存PT。三组**全部128个micro的输入及teacher完整诊断SHA逐项相同**，没有把仅同seed当成实际输入一致性证明。原生随机状态在额外诊断后恢复。训练严格串行；若发生未预期错误，后续组停止、保存异常并退出1。

## 4 两次新尝试与显存问题

|新尝试|结果|证据边界|
|---|---|---|
|`geometry_retest_20261027T093200Z`|A2第62次前向后的检测梯度诊断OOM；61反传、7attempt、2success、5skip；A3/A4未启动，退出1|失败的源码、输入、JSONL、异常及console完整保留，不合并到最终通过计数|
|`geometry_retest_20261027T093447Z`|三组各10success，退出0|从相同原始初始化重跑，未继承失败学生或optimizer|

OOM来自诊断计时的`Mock(side_effect=timed)`保留所有调用参数，进而引用历次GPU batch和特征图。最小修复是用`patch.object(...,new=timed)`普通函数计时，计算、检查和公式不变。旧A2 micro0→60批后allocated由221.8升到5253.6MiB；新A2同micro为199.4→235.7MiB，并完成128次，后续在约234～248MiB附近波动。峰值另外统计，不能与批后快照混用。没有通过降低batch、减少检查或改变AMP初始scale规避问题。

## 5 真实优化、AMP与梯度

|组|Micro/完整前向/反传|optimizer尝试|成功更新|AMP跳步|EMA更新|未缩放分量非有限数|
|---|---:|---:|---:|---:|---:|---:|
|A2|128 / 128 / 128|16|10|6|10|0|
|A3|128 / 128 / 128|16|10|6|10|0|
|A4|128 / 128 / 128|16|10|6|10|0|

默认GradScaler从65536下降至1024，scaled overflow/跳步是真实发生的现象，未隐藏或改写成“全程无非有限梯度”。成功更新同时依据scale变化与fused AdamW实际state.step增量核对；EMA只随成功更新增加。各次正常前向和未缩放检测/KD/逐层梯度检查均通过，teacher始终eval且grad=None。累计8仍按原生损失尺度，没有额外把micro loss除以8。

检测及KD梯度用`autograd.grad`独立测量，不写入p.grad；之后才执行实际scaled backward和累计。逐层梯度针对`6×B×D_l`，表中逐层D本身未乘6B。范数不代表梯度方向，三层共享学生参数的范数不能直接相加。

CPU保存状态复核证明三组均有366/366个学生参数张量、2504190/2504190个元素真正改变，不只是BN缓冲变化；最大参数差约.010026/.010012/.010016，RMS差约.004122/.004053/.004089。投影只含参数，其state哈希也改变；教师完整state（含BN）终检相同。证据：revision下`saved_state_verification.json`与各run result。

## 6 可靠性及P5分析

128个共同增强micro的教师质量分布三组完全一致；A2中的q/rho是外部诊断。逐batch、逐图、逐框、分位数与梯度详见`RELIABILITY_GRADIENT_ANALYSIS.md`及`reliability_gradient_analysis.json`。

以描述阈值a≥.5、q<.1检查GT支持位置，P3/P4/P5的高响应位置遇见数为800/583/0，高响应且低定位质量均为0。P5高响应集合为空，不能把条件比例的null写成“该层教师定位无误”；这也不评价背景误报。阈值仅用于诊断，没有进入FR-KD损失或筛选样本。

|层|rho均值|中位数|P5 / P95|最小 / 最大|
|---|---:|---:|---:|---:|
|P3|0.896011|0.900552|0.848455 / 0.943061|0.364765 / 0.958902|
|P4|0.947974|0.951467|0.908686 / 0.973805|0.861198 / 0.982863|
|P5|0.174327|0.167105|0.068066 / 0.302403|0.057748 / 0.406057|

每组128micro合计P3/P4/P5反向位置数为1/0/61，GT支持内为0/0/1；都是遇见次数，不是独立框数。支持内唯一案例在micro69/P5，增强框d640=20.1244且触及下边界：M=.02781179，a=3.96582e-8，Ma=1.10296e-9，Z=2.07309e-6，Ma/Z=.00053204，q=0且Z未删除该位置。其Q=1.35497e-7、rho=.06535974；若仅给未知质量以[0,1]上界，该位置可能增加的rho最多.00053204，这不是一个实际可用的“修复前q”。全部支持无效位置的非零q计数均为0。

各位置原始LTRB、xyxy、grid、分类响应和支持GT的补充审计另存`geometry_location_audit_complete.json`，通过同序列输入哈希校验，不重新优化，也不重写训练记录。初版只读审计脚本在8个loader batch结束时遗漏iterator重建而停止，失败JSON与源码/日志保留；仅补齐与原训练一致的iterator续取流程，使用新文件名复核，未改变成功训练产物。

|组|P5平均D（未乘6B）|P5平均KD梯度范数（乘6B，总参数）|P5 KD loss份额中位数|P5学生KD/检测梯度范数比中位数|
|---|---:|---:|---:|---:|
|A2|0.351022|27.8045|0.230711|0.105070|
|A3|0.065735|6.8303|0.054793|0.029737|
|A4|0.061265|5.3592|0.051377|0.024444|

这里有实际loss和梯度，支持“本短程轨迹中P5蒸馏相对减弱”，不能写成“P5已失效”或“检测性能下降”。后续模型状态已分化，跨组均值不作q的严格因果效应。每batch还计算同特征A2参考D，首micro同输入同起点配对更适合检查空间加权：P5的A3/A4 loss比1.05168，学生KD梯度范数比2.67204，投影比1.29734。A3/A4实际有效质量最大差1.78814e-7，范数不同并不违反等质量公式，也不说明谁更有效。

按**增强后**d640，<16的382次框观察中，P5逐框global q均值的中位数仅.004615，而P3/P4为.850934/.558677；16～32组P5为.020261。它们含重复采样、Mosaic副本和重叠支持，不能当独立目标数。较小几何、教师定位质量、低a及弱M要分别阅读：极小框支持未消失；低a或小M也进入Z，不能直接当成层级KD减弱的证据；实际KD与梯度另表记录。没有仅凭IoU把误差归因为数据或教师，也没有修改P5权重。

815次有球、209次无球增强图遇见中，无球rho均为null。优化序列没有整batch空GT；另从同Train负样本副本构造8图全负probe，三组均KD=0、检测loss>0、学生梯度非零、投影梯度0，probe无optimizer更新。原生“空标签”warning是该全负probe的预期扫描结果，不是坏标签被跳过。

## 7 EMA、保存、导出与恢复边界

首次成功更新对EMA全部606个浮点tensor与native lerp公式逐项比较，三组最大差0；10次更新后EMA state改变且不含teacher。checkpoint的普通学生、投影、optimizer、GradScaler、EMA、RNG和训练计数保存/重载检查通过；378个已使用optimizer state的step均为10，状态有限。普通导出为FP32 `DetectionModel`，2504190参数，无teacher/projector；与EMA学生参数逐值相同，同输入输出最大差0。仅在Train输入检查eval loss关闭KD，没有运行验证集或测试集。

**上述不构成完整Resume**：保存的是FR类型EMA模型及live student/projector state等工程快照；缺少loader/增强进度恢复验证，未保存独立ModelEMA updates字段（run日志有10）、未实现显式FR重建恢复。最终live-projector没有另存独立哈希字段，但保存时逐值比较通过，checkpoint文件SHA可核验，CPU复核其结构/有限性和变化。当前adapter继续拒绝resume，不用pickle或普通nano加载绕过保护。

## 8 开销与限制

|组|峰allocated / reserved MiB|成功step调用中位ms|8micro尝试窗口中位ms|模型质量函数平均ms/micro|统一额外诊断平均ms/micro|
|---|---:|---:|---:|---:|---:|
|A2|1438.45 / 1580|5.145|4392.70|15.34|180.86|
|A3|1525.15 / 1662|5.570|4869.51|32.97|207.57|
|A4|1524.36 / 1644|5.563|4849.27|32.45|207.58|

测量包含同步计时、额外分量/逐层autograd、同特征A2参考、JSON落盘及统一教师诊断，不能当正式训练吞吐或部署推理延迟。quality_functions是prepareGT/score/decode/foreground/level loss之和，不含全部外部诊断；A2本身不算q，而跨组统一诊断仍算q。逐GT循环和标量检查的同步成本仍值得后续独立优化，本轮保留全部数值检查，没有重写核心。128micro平台说明短程无持续增长，不保证100轮内存或热稳定性。

## 9 保护与正式准备度

执行前新快照涵盖56893项E09外部受保护内容、230项本轮前已有E09文件及39928项原数据库存stat；本轮前数据库存已经不同于上轮38723，使用当前实际快照，不改写上一轮记录。原Val/Test图片标签只stat，不读取内容。56893项内容SHA均相同，230项旧E09文件除六个授权源码/测试修改外全部相同，旧失败目录及root旧报告/JSON/配置/权重检查记录保留；Train64的128个源/副本文件对及隔离检查通过。

**整个数据库存的综合保护结果并非全部通过。** 唯一变化是`datasets/v3/data.yaml`于09:34:43 UTC从138变为127字节。另一个只读V3审查线程曾打印旧配置，当前与该参考的差异仅是`path: .../datasets/beijing-25_16`改为`path: .../datasets/v3`；没有查到具体写入者，不能把变化归于该线程或人类。本轮不使用V3，此路径不在E09训练配置中，v1及其Train副本无变化；没有回滚或修改外部文件。详见revision的`workspace_data_difference.json`。综合保护JSON保持`ok=false`，不能为取得通过而忽略这个差异；正式工作区冻结前需确认其来源。

初次核验记录`protection_after.json`、`change_manifest.json`保留。含最终报告和差异说明的新清单为`protection_after_final.json`、`change_manifest_final.json`，同样不把外部变化静默改成通过。所有本轮主动新增/修改的脚本、日志、checkpoint与缓存位于E09；原数据目录无新增cache。

核心短程验收通过，正式启动条件仍见`FORMAL_EXPERIMENT_READINESS_RETEST.md`：完整FR恢复与中断一致性、A0/A1公平编排、正式epoch/warmup/AMP/EMA时钟和模型选择/保护协议需另行完成。本轮没有启动100轮、运行Val/Test精度或commit/push，也没有把短程loss或梯度改变解释成FR-KD有效。
