# 几何契约修复复验：独立验收审查

日期：2026-10-27（Asia/Hong_Kong）。判定：**CONDITIONALLY READY——有界真实数据工程路径通过；正式100轮与性能/精度研究仍有前置条件，不能直接启动。**

审查对象为`runs/geometry_retest_20261027T093447Z`及根目录`integration_retest_results.json`。审查采用保存的JSON/JSONL、源快照、日志和产物SHA，不重跑模型、GPU或训练。本审查作者另编写了`audit_geometry_locations.py`，该脚本须由根代理显式执行；编写脚本本身不作为新的定位实测证据。

## 1 独立核对范围与结论

逐项核对三份`result.json`与总结果内容相同；每组读取128行`batches.jsonl`、16行`optimizer_attempts.jsonl`以及128份前向前`inputs/micro_*.json`。每组状态为passed：

|组|实际输入/micro前向/backward|optimizer尝试|成功更新|AMP跳步|EMA更新|
|---|---:|---:|---:|---:|---:|
|A2|128 / 128 / 128|16|10|6|10|
|A3|128 / 128 / 128|16|10|6|10|
|A4|128 / 128 / 128|16|10|6|10|

各次成功更新均由8个micro累计，未额外将micro损失除以8。此表描述真实受控loop，不表示完成20轮epoch训练；loop_epoch_clock仍为0，full_epochs_claimed=false。配置的epochs20仅用于原生setup，未调用完整epoch训练循环、模型选择或Val/Test评估。

三组初始student/teacher/projector完整state哈希相同。原始增强batch哈希、归一化后img/bboxes/batch_idx/cls的整体哈希和逐张量哈希，在全部128个对应micro均严格相同；实际文件中的来源、形状和输入证据可逐项追溯。128个micro不是128个独立场次/独立样本，含Train64重复取样及Mosaic。

## 2 损失、梯度、AMP与计数

本审查递归检查保存的批次与尝试记录，所有已保存浮点数均有限；det/KD及分层未缩放分量梯度范数没有NaN/Inf。每次真实更新的AdamW state.step增量均与success布尔值相符，EMA_updates累计值也与成功次数相符。

三组scale路径完全一致：前6次尝试依次65536→32768→16384→8192→4096→2048→1024，均跳步；之后10次成功，最终scale1024。跳步时`norm_before_clip=null`，成功时有有限裁剪前范数。

必须区分两类梯度：额外`autograd.grad`测得的**每micro未缩放分量梯度**有限，不代表GradScaler实际累计反传后的梯度每次都有限。6次scaled-gradient overflow在unscale后仍表现为非有限，真实step被跳过并降scale；不能把这些失败尝试写成“所有反传梯度均正常”。它们也不是loss非有限或几何错误。运行没有降低初始scale来隐藏该现象。

新增源快照使用`patch.object(..., new=timed)`普通函数，避免前一个失败run的MagicMock调用历史保留每micro GPU张量。三个128-micro运行均完成；保存的批次末allocated显存首/末分别约A2 199.40/234.24MiB、A3 285.18/320.32MiB、A4 286.69/234.63MiB，与此前每micro约83.86MiB的线性累积不同。仍不能由此推断100轮显存稳定性或无诊断正式训练性能。

## 3 A2隔离、A3/A4质量与无效几何

A2全部384条模型分层记录的Q/rho均为null、geometry_computed=false，证明默认模型路径没有将定位q用于损失。其外部教师质量分布由独立诊断生成，必须称diagnostic_Q/diagnostic_rho；aggregate中的同类指标不是A2实际执行的定位加权。

128个对应micro中，三组外部诊断的逐层Z/Q/rho严格相同，符合固定教师和相同增强输入。A3/A4各自记录的两种有效质量最大绝对差为`2.9802322387695312e-8`；直接比较A3与A4实际有效质量，最大绝对差为`1.7881393432617188e-7`，处于FP32舍入范围。结合源码的共同Z+1e−9/C分母及rho=Q/Z、72项回归测试和手算控制，支持本次等质量工程验收通过。它不要求A3/A4的loss、梯度或优化轨迹相同。

独立核对A3保存的几何统计，128个micro合计P3有1个反向位置观察、P4为0、P5为61；只有P5的1个观察位于GT支持内。它出现在micro69：M=0.027811791747808456，a=3.965817185758169e−8，Ma=1.1029648305793671e−9，该层Z中占比约0.00053204，支持内无效位置的非零q计数为0。该位置没有被从GT支持或Z剔除；q=0契约被实际训练批次触达。

这些是运行期间的位置观察计数，不是独立对象数或普遍发生率。原始batch记录没有存每个无效位置的row/col/xyxy，定位补充审计应通过相同128输入哈希及冻结教师输出重建获得；本文件不把仅编写补充脚本视为已完成定位证据，也不将低Ma一例概括为所有无效预测均无影响。

## 4 EMA、负样本与保存产物

每组`first_EMA_update_check.json`均核对606个浮点state张量，与原生lerp公式最大绝对误差为0；教师不在EMA中。最终EMA更新数10且state哈希改变。这里采用成功step才更新EMA的受控规则，与原生optimizer_step在尝试后无条件更新EMA不同。

独立全负Train副本探针各含8图，KD=0、原检测损失为正、学生梯度范数为正、投影梯度范数0；探针在独立clone上反传且optimizer_updates=0。它是负监督工程检查，不是无球误报率评估。EMA在Train batch上的eval-loss检查KD=0，也不等于运行Val/Test验证器。

六个文件（工程checkpoint和普通EMA学生各三份，共两类×三组）的SHA由本审查流式重算，均与lifecycle记录相符。执行源及passed记录显示运行中完成了live学生/投影重载比对、普通EMA学生保存/加载后的FP32输出逐值相同，最大输出差0；本审查没有再次加载模型或重跑这些输出。

上述工程checkpoint保存live student/projector、EMA、optimizer、scaler、RNG和计数，不是已验证的完整resume。当前适配器仍fail closed拒绝resume；loader/增强进度、中断累计梯度和正式epoch时钟没有恢复验收。没有best.pt或精度选择意义，普通学生不能代替完整恢复检查点。

## 5 先前测试与存档重放

`unit_test_summary.json`从根代理保存的unittest.log提取72项通过、0失败/错误/跳过、55.328s；原52个测试ID全部保留，新增20个，4个CUDA/overflow相关用例均实际执行。该摘要作者没有自行重跑测试。

`integration_replay_results.json`记录三组在存档真实增强batch上的完整损失和反传通过、0次optimizer更新；教师FP32/AMP解码与已归档输出最大差均为0。它与本节有界优化记录分别构成“真实反例单batch”和“真实loader多次更新”证据，不互相冒充，也不覆盖旧失败记录。

## 6 正式实验前仍须解决的条件

1. **完整FR恢复**：实现并验收显式FR身份、variant/teacher/source契约、投影、optimizer、GradScaler、EMA、RNG、loader/增强和成功步进度的恢复；对连续与中断训练进行预先声明容差的比较。当前普通导出和工程快照不能解除此阻塞。
2. **正式公平编排**：冻结A0/A1/A2/A3/A4的同起点、预算、seed、增强、LR/warmup、accumulate、close_mosaic、criterion epoch update、模型选择与失败退出规则；明确正式EMA采用attempt还是success时钟，不能悄然混用。短loop固定LR、无epoch更新不能代表100轮完整配方已验收。
3. **长期资源与诊断策略**：移除MagicMock保留机制后仍需较长受控稳定性检查；当前额外分量autograd和强同步计时有开销，应冻结正式诊断频率并验证不改变实际梯度/RNG。此处数据不作为部署延迟或正式训练吞吐指标。
4. **研究评价与来源边界**：正式Val模型选择、锁定Test与独立场次测试另行授权；保留旧教师曝光限制、v1同场次性质、逐框尺寸与图级困难标签区别、多seed和A3/A4相同误报工作点比较。当前没有检测精度、显著性或FR-KD有效性结论。
5. **保护终检**：根代理应完成本轮源码/库/旧run/原数据与权重保护清单对比、运行源快照和产物索引；本审查只核对上述已保存内容及产物SHA，不替代完整保护验收。

本轮核心真实训练路径已通过，因此不再因旧几何断言或已定位的诊断引用泄漏判为NOT READY；但上述条件未解除前仍不能直接启动正式训练。**CONDITIONALLY READY指工程复验取得进展，不是方法有效、论文投稿就绪或正式启动授权。**

## 7 最终补充审计与工作区差异

以下为本文件初稿之后读取新增产物的结果；本审查仍未运行GPU。根代理对新增定位脚本补齐与原loop相同的iterator续取后执行，初次失败输出及源码/console保留，最终使用新文件名`geometry_location_audit_complete.json`，没有覆盖成功训练run或旧失败记录。

本审查已读取最终定位记录：status=passed、全部128个输入哈希匹配、setup后教师no_grad前向46次，training_loss/backward/optimizer_step均0；教师、学生与投影state均保持不变。62个反向位置观察逐项留存原始LTRB、xyxy、行列/网格、a/M/q/Ma与支持GT，P3为1、P5为61，GT支持内为1。支持内案例是micro69、增强图0、P5位置398（row19/col18），rawLTRB=(-0.255859375,0.3974609375,0.15625,2.701171875)，原xyxy=(600.1875,611.28125,597,710.4375)，q=0；支持GT索引1，d640≈20.124449，M≈0.027811792。它与训练记录的计数及质量一致。这是教师输出和几何位置补充证据，不是新增优化、独立场次测试或检测有效性证据。

同时读取了初次`protection_after.json`和`workspace_data_difference.json`。56893项E09外部受保护内容SHA均匹配、无丢失；230项旧E09文件中224项未变，另6项属于已授权源码/测试变更，无未授权修改；Train64物理副本核验通过。但39928项原数据库存stat中存在唯一差异：`/home/misaka/workspace/datasets/v3/data.yaml`在快照期间由138变为127字节，原清单没有新增或丢失文件。综合保护结果因此真实为`ok=false`，不能改写为全部通过。

记录中当前V3 YAML路径为`datasets/v3`，另一个只读线程先前打印的参考内容为`datasets/beijing-25_16`；该参考不是本轮before内容哈希，且没有已确认的写入记录。因此只能称**写入者未确认的同期差异**，不能归因于该线程、根代理之外的任何特定代理或人类，也不能据此声称已完成责任定位。本轮E09配置不使用V3，v1/Train64及受保护历史内容通过，不把这一点升级为全工作区未变。没有回滚或修改V3文件。

本审查维持CONDITIONALLY READY的有界工程结论，并将**确认同期配置差异来源、完成工作区冻结与最终保护审计**列为正式启动阻塞。根代理应另存`protection_after_final.json`及`change_manifest_final.json`，覆盖本追加文档等最终交付，保留初次false及差异记录；最终清单也必须如实保留该未归因差异。
