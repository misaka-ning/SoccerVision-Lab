# E09 有限反向教师框的几何契约修复

本文件先记录本轮授权后的实现规则，再填写核验结果。仅修改E09独立实现；不修改安装库、论文、既有数据/权重或历史运行。修改前快照：`revisions/geometry_contract_v2_20261027/protection_before.json`，旧源码保存于同目录`before/`。

## 规则与定义域

1. 依照Ultralytics 8.4.173的`make_anchors(...,0.5)`与`dist2bbox(...,xywh=False)`保留FP32原始像素xyxy；有限的负宽或负高不再造成全batch解码异常。不得交换端点、取绝对宽高、裁框、NMS或置信度过滤。
2. 原NaN/Inf、FP32溢出、reg_max、raw字段/flatten布局、GT、stride和坐标平面检查继续生效。
3. 将式(5)的IoU定义域显式扩展：有限反向框（`x2<x1`或`y2<y1`）与有限零面积框的定位质量定义为0。合法正面积框仍仅与本单元具有GT支持的对象计算原始IoU并取max。
4. 无效位置的GT支持`M`、分类响应`a`及`Z=sum(M*a)`完整保留。A3只在分子通过`q=0`禁止无效几何知识；不得把无效位置从分母删除。A4仍使用`rho=sum(M*a*q)/Z`，稳定项仍`delta=1e-9/C`。
5. A2默认不解码教师框、不计算IoU；`diagnose_a2_quality=True`可额外计算质量诊断，不能改变A2损失。未计算质量的Q/rho等记为null，不伪造为0。跨组定位分析在外部统一诊断中进行。
6. 每层记录反向框总量、GT支持位置数量、对应M质量、Ma质量/比例和分类响应统计；零面积另记。空集合统计为null。几何计数与权重均detach。

这属于原式(5)对无效几何的定义域补充，不新增研究损失。式(6)(9)、GT检测监督、投影、教师冻结和batch缩放不变。已有真实失败记录必须保留：旧实现的全局反向框拒绝不符合实际原生head可产生的有限坐标输出。

## API约定

- `decode_teacher_boxes(raw,head)`：返回原始FP32像素xyxy，保留有限反向/零面积几何。
- `foreground_weights(gt,hw,stride,decoded_boxes_level=None,*,return_stats=False)`：默认双返回；有decoded时`(M,q)`，无decoded时`(M,None)`。`return_stats=True`额外返回几何统计字典。
- `level_loss(...,quality,variant)`：A2允许`quality=None`；A3/A4要求质量张量。A2无质量时`Q/quality_mass/rho/effective_mass_a3/effective_mass_a4`为null。
- `ForegroundReliabilityDistillationModel(...,variant,diagnose_a2_quality=False)`：默认A2定位无依赖；A3/A4照常计算定位质量。

## 核验状态

已完成两个core文件的最小修复、72项完整回归、存档真实batch三组完整前反传，以及A2/A3/A4各10次成功optimizer更新。此前失败与CPU条件统计属于各自时点的产物，不重写为成功训练，也不能据本修复宣称FR-KD精度有效。

### 修复依据

安装库`nn/modules/head.py`的`forward_head`直接拼接四方向回归值；当前`reg_max=1`的DFL为Identity，`_get_decode_boxes`调用原生距离解码，没有保证每个位置的原始距离非负或解码宽高为正。负的单方向距离也不等于反向框，只有解码后的`x2<x1`或`y2<y1`构成反向几何。

只读核对的[真实首batch同配置重建诊断](runs/failure_diagnostics_20261027T081514Z/failure_diagnostics.json)显示：FP32与AMP均在P5的3200个位置中出现1个反向框，三层GT支持处反向框均为0；P3/P4虽有负方向距离，反向框计数仍为0。官方距离解码与native head转为xyxy后的最大差分别为`6.103515625e-05`与`0`，均通过既定容差。这说明旧失败来自过强的全局几何断言，而非已证实的解码坐标错误。该证据来自重建batch；原失败batch没有保存哈希，不能宣称两次输入字节一致。

### 实现边界与统计字段

`foreground_weights(...,return_stats=True)`返回`geometry_computed`、`invalid_geometry_mask`、`invalid_geometry_positions`、`invalid_geometry_supported_positions`、`invalid_geometry_supported_Msum`及`zero_area_geometry_positions`。模型不保留位置mask，另记录无效位置的Ma总量及其占Z比例、全部无效位置和GT支持无效位置的分类响应均值/最大值。外部统一诊断可依据位置mask进一步给出完整分布。

默认A2没有定位相关统计，字段为null；这表示未计算，不能当成“无无效框”或“rho=0”。A2主动开启诊断后，损失仍仅由M、a和特征误差决定。A2默认分支仍验证raw输出有限性、shape/flatten布局、head的nc/nl/reg_max/raw四通道及stride与当前输入的坐标平面。

### 已运行检查

两个core文件通过Python语法编译。一个CPU独立数值冒烟构造GT支持处反向教师框，确认原始反向坐标不变、该位置`M=1`且`q=0`、`Z=1`保留；A2无需q时损失为1，A3/A4均为0，学生反传梯度有限。这个构造检查没有调用训练循环或GPU，不替代回归测试，也不代表检测精度结果。

### 本轮完成证据

|结论层次|结果与来源|
|---|---|
|数学公式|式(6)(9)保持；128个公共micro跨A3/A4有效质量最大差1.78814e-7，非损失/梯度相等|
|几何处理|有限反向/零面积q0并保M/a/Z，默认A2不需q；原P5负宽在存档回放中仍逐值存在|
|工程测试|72通过、0失败/错误/跳过；旧52个测试ID全部保留，新20项，见revision/unit_test_summary.json|
|真实回放|integration_replay_results.json：三组teacher FP32/AMP解码与原存档最大差0，loss及学生/投影梯度有限|
|真实优化|geometry_retest_20261027T093447Z：三组均128micro/128backward/16attempt/10success/6AMP skip，教师参数及BN不变|
|训练产物|EMA10次、普通nano2504190参数导出无teacher/proj且输出一致；checkpoint数据完整性验证通过，见revision/saved_state_verification.json|
|正式准备|CONDITIONALLY READY：完整Resume、正式A0/A1及epoch预算编排仍需解决，见FORMAL_EXPERIMENT_READINESS_RETEST.md|
|论文有效性|未验证；没有Val/Test精度评估或100轮结果|

新增集成脚本同时解决前向前证据持久化与错误退出码。复验曾出现计时Mock保存历次GPU参数导致OOM，原失败run/source/console保留；仅改为普通计时函数后从同一起点重跑，显存增长消失。所有数值检查及默认AMP初始scale保留，6次scaled overflow按GradScaler正常跳步记录，不混写为未缩放异常。

一次真实支持内反向框也在micro69/P5被观察到：q0，M和Ma非零，Z保持，统一诊断与位置审计可追溯。几何规则没有仅依赖“背景可能反向”的假设。

最终保护及修改SHA清单见revision下protection_after_final.json、change_manifest_final.json。E09使用的v1/Train64、旧证据和外部内容哈希通过，但数据库存发现一项未归因的v3/data.yaml路径并发变更，综合protection保持false；见workspace_data_difference.json。真实指标、计时边界与未完成项以INTEGRATION_RETEST_REPORT.md及可靠性/梯度报告为准。本契约文件中的工程状态不自动升级为方法有效性结论。
