# E09 正式实验准备度

2026-10-27，结论：**NOT READY**。本轮真实Train路径的A2/A3/A4均首次前向失败，0次backward、0次optimizer尝试、0次成功更新，未达到每组10次成功更新门槛。不能据已有52项合成测试或本地AMP检测预检称已满足正式训练条件。

## 已建立的证据

- 真实8.4.173源码合同、论文式(6)/(9)归一化、原始GT监督、一次batch缩放及教师冻结机制的只读审查，见`integration_source_audit.md`。
- 从v1 Train独立复制64图/标签、逐项来源与SHA、左右目/无球/小球/困难图覆盖；没有借用Val/Test。native标签缓存隔离在E09。
- 真实原生`_setup_train`、原生增强loader、fused AdamW与GradScaler/EMA对象构造；三组student/teacher/projector初始state哈希相同。
- 本地Train两图FP32/AMP postNMS检测检查。教师非空一致；学生为空结果，不能泛化为所有稠密回归稳定。
- 串行三组共同失败异常与零更新计数原样保留，独立审查见`integration_failure_review.md`。
- 既有内容及原数据库存前后保护核验，具体范围/遗漏边界见`integration_guard_before.json`与`integration_guard_after.json`。

## 阻塞与通过门槛

|优先级|问题|正式训练前的必要通过条件|
|---|---|---|
|P0|教师reg_max=1原始输出含无效几何，公共dense断言阻止全部三组|明确无效教师框契约；在另行授权改动中保留NaN/Inf/坐标错位报错，用真实失败样本验证合法解码与无效处理；不能静默调换坐标或关闭全部检查|
|P0|真实前反传及成功优化未验收|同固定Train64与起点，先单batch完整反传，再A2/A3/A4各10～20次成功更新；分别记录micro/backward/attempt/success/overflow，异常停止|
|P0|真实可靠性与梯度未测|逐batch/逐层Z/Q/rho/M面积/有效位置/loss/梯度，分有球、无球、逐框d640；均值/中位数/P5/P95/最小/最大；空GT可靠性null|
|P0|等质量只完成源码/代数审查|每个真实batch逐层核对A3和A4有效质量；q不得进A3分母，rho分母不得加delta；同量不要求同loss/同梯度|
|P0|教师/学生/投影更新、负样本机制未验收|教师所有grad=None且参数/BN冻结；学生与投影有限非零梯度和实测更新；真实全负batch KD=0、检测负监督与学生梯度正常|
|P0|EMA、普通导出、checkpoint未到达|成功更新后EMA仅包含正确学生/投影而无教师；普通nano不含教师/投影；导出前后权重和输出一致；保存live/EMA/optimizer/scaler/计数并核对有限性|
|P0|完整resume明确不支持|实现显式FR恢复，验证连续训练与中断恢复在optimizer、GradScaler、EMA、投影、RNG、loader/增强进度及成功步计数上符合已声明的可复现容差；保留当前fail-closed保护直到通过|
|P1|失败早于数据哈希落盘，跨组增强一致未验证|在前向前落盘batch来源/增强tensor与GT SHA、attempt事件；三组实际逐micro比较，诊断不扰动增强RNG|
|P1|runner捕获失败后原版本退出码0|未来编排失败返回非零，并始终保留status/failure证据；外部自动化同时检查结果JSON|
|P1|短程与原生正式loop时钟不同|冻结正式epoch/warmup/accumulate/close_mosaic/criterion update/EMA overflow行为；不把本轮setup epochs20视为训练了20轮|
|P1|性能与显存稳定性未测|RTX4060记录成功step耗时、峰值显存/趋势、loader等待、质量计算和CPU同步；检查保留，性能建议另案实现与复验|
|P1|A0/A1公平编排尚未冻结|同init/teacher/划分/预算/seed/增强及模型选择；A0保留全部检测监督，A1复用原生KD；配置和源快照、成功更新审计、互斥/错误退出均明确|
|P1|正式评估协议与外部泛化边界|正式阶段单独授权Val模型选择及锁定Test；明确v1同场次性质、旧曝光历史、多seed及独立场次测试缺口；本轮绝不补跑精度|

## 下一次最值得执行的验证

先处理本轮真实反向框反例的**有效性契约回归测试**：在保持one-to-many原生解码、分类融合、GT面积支持和式(6)/(9)不变的前提下，证明所选无效框处理仅影响已声明的情形，且不会掩盖非有限输出、坐标错位或削弱GT检测监督。未完成该项，不重试优化或开启100轮。

契约修复审查通过后，复用本轮Train64、source SHA、seed42、初始化和实际配置，在新的E09 run串行复验A2/A3/A4；保留本轮失败目录。完整短程更新、可靠性诊断和生命周期验收通过后重新判定READY/CONDITIONALLY READY/NOT READY。

## 判定规则

- **READY**：真实短程核心训练及必要保护全部通过，影响正式公平性、保存/恢复与数据安全的阻塞清除。
- **CONDITIONALLY READY**：核心真实训练已通过，但存在能在正式启动前明确解决的工程限制；不得掩盖未通过的核心路径。
- **NOT READY（本轮）**：核心训练在首次前向失败，真实梯度/优化/EMA/可靠性与产物验收均未完成。失败不是“精度不好”，也不能解释为FR-KD无效。

完整证据与未测项见`INTEGRATION_REPORT.md`和`integration_results.json`。本文件不授权启动正式训练或更改FR-KD数学定义。
