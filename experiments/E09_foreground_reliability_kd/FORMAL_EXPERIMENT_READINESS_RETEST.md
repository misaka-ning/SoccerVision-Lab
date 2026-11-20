# E09 正式实验准备度更新：几何修复复验版

2026-10-27。结论：**CONDITIONALLY READY**。几何处理、完整回归、真实前反传及三组短程优化已通过；正式100 Epoch实验尚未获工程全条件验收。本报告保留旧`FORMAL_EXPERIMENT_READINESS.md`的历史NOT READY记录。

## 已通过

|层面|证据与结论|
|---|---|
|数学公式|式(6)q不进Z分母，式(9)rho=Q/Z且无delta；128个共同micro的A3/A4有效质量最大差1.78814e-7|
|几何契约|原始FP32 one-to-many解码不变；反向/零面积q0，M/a/Z保留；非有限/布局/stride错误继续报错|
|工程测试|72项通过，原52项ID全部保留，新20项覆盖真实反例与A2解耦；CUDA相关用例未跳过|
|真实失败回放|存档增强batch三组完整loss/backward通过；教师FP32/AMP解码均与原存档逐值相同，负宽框仍记录|
|真实更新|A2/A3/A4各128micro、16attempt、10success、6AMP skip；unscaled分量检查有限，数据/teacher诊断128个SHA逐项匹配|
|冻结与训练参数|教师参数/BN不变，grad=None；学生366个参数张量及投影实际变化，不只BN变化|
|负监督|Train全负8图probe：KD0、检测loss>0、学生grad>0、投影grad0，rho=null|
|EMA/产物|EMA10更新且无teacher；首次606浮点tensor符合native lerp；checkpoint保存/重载数据完整性通过；普通nano无teacher/投影、参数和输出一致|
|显存及错误保护|修复计时Mock的历史引用保留；新128micro平台；曾失败run退出1、后续组停止，证据保留；最终成功退出0|
|E09数据与历史文件|Train64物理副本、缓存隔离和输入SHA通过；56893内容哈希及旧E09授权边界通过。整个数据库存另有1项V3配置并发差异，不能称全局保护通过|

## 正式启动前仍须解决

1. **完整Resume未支持。** 不顺便扩大本轮实现范围。需显式恢复FR模型/投影、optimizer、GradScaler、EMA更新时钟、Python/NumPy/torch/CUDA RNG、sampler/loader和增强进度、训练进度，并做中断与连续训练的一致性验证。工程checkpoint虽含主要tensor/state，没有独立ModelEMA updates字段，不能当完整可恢复状态；当前fail-closed拒绝保留。
2. **A0/A1正式编排未冻结。** 本轮只验收A2/A3/A4。无KD与原生KD需同起点、同预算、同增强轨迹/负样本口径及独立run保护；不能以历史不同早停轮数代替。
3. **正式训练时钟待核定。** 本轮固定LR/warmup0/close_mosaic0、成功后EMA，setup epochs20不是实际20轮。正式100轮的warmup/accumulate/criterion update、close_mosaic、scheduler、overflow与EMA策略及成功更新计数须预先固定并复核。每组6次AMP skip是真实现象，不删除；正式公平预算要说明跳步和已见样本。
4. **正式数据/评估编排另行授权。** 扩展到完整Train时仍需只读隔离缓存、源清单、互斥与容量保护；Val模型选择和锁定Test只在正式阶段进行。本轮不评估。v1同场次片段留出、旧教师曝光边界及独立场次测试缺口继续保留。
5. **长程性能未验证。** 新128micro未见旧式显存线性增长，不能保证100轮。同步计时/完整诊断额外开销显著，正式日志频率、profiling和存储容量需独立设计；不能通过删除检查或改变P5损失加速。
6. **并发工作区变更来源待确认。** `datasets/v3/data.yaml`在快照期间改变，仅路径由失效旧名改为v3；E09不使用它，v1、Train64、历史结果及模型哈希通过。尚未确认写入者，综合protection仍为false；保留原审计和`workspace_data_difference.json`，确认来源后再冻结正式工作区，不能自行改回外部文件或静默排除。

P5平均rho约.174，极小框质量偏低且真实KD loss/梯度减弱，属于需要正式消融检验的机制现象；它不是阻断本轮短程验收的数值错误，也不证明检测改善或退化。本轮不添加尺度补偿、质量下限或调整权重。

## 下一步

最优先补齐**FR专用中断恢复与连续训练对照**，然后冻结A0/A1与A2～A4正式时钟和预算。上述启动条件完成并重新审查前，不将本轮CONDITIONALLY READY改称正式实验已经READY，不启动100 Epoch。

完整证据：`INTEGRATION_RETEST_REPORT.md`、`integration_retest_results.json`、`RELIABILITY_GRADIENT_ANALYSIS.md`及本revision的测试、保存状态、保护与独立审查记录。工程通过、正式准备和论文方法有效性是三个不同结论。
