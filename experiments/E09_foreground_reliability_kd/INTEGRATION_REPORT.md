# E09 真实 Train 数据集成验收报告

日期：2026-10-27。结论：**NOT READY**。A2、A3、A4 均完成真实原生训练管线构造和首个增强 Train batch 的取样，但均在首次训练前向的教师框几何检查处中止；每组成功 optimizer 更新为 **0/10**，backward 为 **0**。本轮没有完成真实数据短程优化验收，不能进入正式 A0～A4 公平训练。

这是失败验收记录，不是精度实验。没有启动正式100 Epoch训练，没有运行原始Val/Test评估，没有修改FR-KD核心、损失公式、论文、历史实验、原始数据或已安装库，没有提交或推送Git。失败之后只进行了独立的无优化诊断，没有绕过断言继续训练。

## 1 证据入口及适用范围

|证据|作用|
|---|---|
|`integration_results.json`|最终机器可读结论、成功/失败/缺测状态及证据引用|
|`integration_config.yaml`|最终尝试使用的显式配置和受控循环约定|
|`train_subset_manifest.json`、`integration_data_verification.json`|64张Train成员、选择原因、原路径、图像/标签SHA、尺寸与副本隔离|
|`integration_guard_before.json`、`integration_guard_after.json`|执行前后选定文件内容与原数据库存保护对比|
|`integration_source_audit.md`|当前8.4.173实际接口、生命周期、AMP/EMA/保存边界的只读审查|
|`integration_failure_review.md`|独立复核失败位置、零更新及不能推出的结论|
|`runs/failure_diagnostics_20261027T081514Z/`|同配置重建的教师FP32/AMP几何、逐图/逐框尺寸诊断、Train图及原始增强batch存档；不是checkpoint|
|`runs/integration_20261027T075437Z/`|最终尝试的A2/A3/A4配置、初始化哈希、AMP预检、optimizer配置、progress和完整异常|
|`runs/integration_20261027T074930Z/`、`runs/integration_20261027T075145Z/`|此前AMP检查编排失败的原始记录，未覆盖|
|`FORMAL_EXPERIMENT_READINESS.md`|正式实验阻塞项及复验门槛|

已有`verification.json`的52项合成测试、`readonly_weight_smoke.json`的合成输入前反传保持原样；它们不是本轮真实训练通过的证据。旧`README.md`中“本次没有构造真实训练管线”等描述属于此前最小实现阶段，新增真实数据证据以本报告为准，未回写旧文件。

源码与失败审查文件保留各自审查时点的证据边界；后续独立诊断补充的反向框计数、FP32复现及解析前景统计见6.1。原始诊断JSON的`actual_rho_reason`采用泛用异常说明，不能据此误读为本batch支持内也有无效框；本次支持内无效数为0，训练rho为null是因为背景位置触发全dense断言，汇总JSON另附这一澄清。

## 2 研究规格、源码与历史记录核查

研究规格的两份文件及用户指定的E09文件均存在并已读取。论文/证据仍称候选方法尚未实现，是写作时点的状态；E09实现报告记录后续最小实现，二者为时间差异，本轮不修改规格。`frkd/contract.py`在运行前核对Ultralytics **8.4.173**及10个依赖模块SHA；安装的`nn/distill_model.py`为`190311d996f9964a9f4302a41f43bd25f3b482516270e148df16f491b9d4fc9b`。

只读核对E01运行记录、E05/E06实际run的`train.yaml`、`args.yaml`、初始化/教师来源及E09合同。学生起点是E05与E06共用的单类迁移初始化 **init.pt**，不是E05训练后的best，也不属于E07暖启动轨道。

|角色|实际路径（相对项目根）|SHA256|
|---|---|---|
|学生初始化|`experiments/E05_yolo26n/runs/20261023T023231Z_s42_90bcea/init.pt`|`c3da7bd3f2ef6107640c36e8fb34dcef304b195f3115b958612cef711e062710`|
|E01教师|`models_list/E01_baseline.pt`|`285c198aff043fe7e7486515dbdc1a2cc02db5daf9a0f55f8ce3c6cabf2743ac`|
|配方来源|`experiments/E06_distillation/runs/20261023T034325Z_s42_KD1_f1347d/train.yaml`|纳入执行前后保护快照；实际变更列于配置节|

v1的`lists/train.txt`保存历史`dataset_versions/football_holdout_20261019_v1`绝对路径，该目录目前不存在。没有修补原清单：依据v1 manifest的usage=train、原清单成员一致性及内容SHA，显式映射到实际`datasets/v1/images/train`和`labels/train`后复制。此差异完整记录于子集manifest。

旧教师初始化曝光的声明与未知部分继续按`weight_exposure.json`及论文证据处理，本轮不升级为完整曝光审计通过。没有把v1同场次片段留出改称独立场次测试，也没有打开Test图像或标签。

## 3 数学实现与坐标审查

设`e=mean_c((projected_student.float()-teacher.detach().float())²)`，`a=sigmoid((s_many+s_one)/2)`并取类最大值，`M`为增强后GT与网格单元的连续面积覆盖最大包络，`q`为支持该位置的GT与该位置one-to-many教师框的最大IoU。

```text
Z = sum(M*a)                 Q = sum(M*a*q)
delta = 1e-9 / C
A2 = sum(M*a*e) / (Z+delta)
A3 = sum(M*a*q*e) / (Z+delta)
rho = Q/Z when Z>0, else 0
A4 = detach(rho) * A2
```

|规格|实际实现|本轮结论|
|---|---|---|
|式(4)GT支持|`prepare_gt`接收当前batch归一化xywh，按当前W/H转像素xyxy，裁边后连续覆盖；多GT取max|源码符合；输入来自原生增强链路，不以原始txt替代增强GT|
|式(1)分类融合|两支raw分类logit先各乘0.5相加，再sigmoid；不平均两支概率或框|保持原生机制|
|式(5)定位|P3/P4/P5顺序，stride 8/16/32，meshgrid ij与展平顺序；`make_anchors(...,0.5)`，one-to-many raw ltrb经`dist2bbox(...,xywh=False)`乘每位置stride|解码参数化符合当前reg_max=1；真实输出的有效几何契约触发失败，见下节|
|式(6)A2/A3|共用Z+delta；q只入A3分子；FP32累计，teacher/GT权重detach|源码符合，真实逐层损失未执行完成|
|式(9)A4|rho分母仅Z，不含delta；A4整体乘rho|源码符合，真实同质量检查未到达|
|有效质量|A3为Q/(Z+delta)，A4为(Q/Z)Z/(Z+delta)，Z=0均可微零|代数相同；不等于已取得真实训练数值验证，也不等于空间梯度相同|
|式(8)总损失|完整调用学生原始GT loss；KD三层直接求和×dis=6，再仅乘batch一次|源码符合；失效前已经过原检测loss有限性检查，未反传|
|训练结构|原生P3/P4/P5投影、hook、教师冻结继承；背景系数0|未改动；真实参数更新与移除导出仍缺测|

极小目标、空GT、多框、边界和非有限数的原有测试保留。本轮没有因失败改变覆盖、IoU、归一化、稳定项、异常检查或GT标签。

## 4 Train隔离子集与实际训练设置

64张均由v1 Train复制；48张有球、16张无球，共50框、2张多球，左右目各32张、64个源帧时刻。按图级标签计Small18、Occluded16、Blurred18；这些是多标签图级统计，没有赋给图内各框。逐框原图letterbox到640的`d640=sqrt(w640*h640)`分组：<16为12框，[16,32)为9框，[32,96)为29框，≥96为0。这是按诊断配额选择的子集，不代表Train总体分布比例，也不是精度测试集。

数据视图为`integration_data/{images,labels}/train`中的物理副本，不使用符号/硬链接。`cache=False`仍生成原生标签缓存，实际路径仅为`integration_data/labels/train.cache`。数据YAML的val也指向这64张Train副本，仅满足原生`_setup_train`构造loader的要求；没有指向真实Val/Test，没有调用validator、`.train()`、`_do_train()`或`final_eval()`。日志出现`val: Scanning`是扫描同一Train副本，不是验证评估。

|设置|实际值及边界|
|---|---|
|环境|Python3.10.12、PyTorch2.9.1+cu128、Ultralytics8.4.173、RTX4060；原生日志CUDA可用内存7805MiB|
|输入/seed|640×640，batch8，seed42，deterministic=True，workers0，cacheFalse|
|optimizer|原生构建fused AdamW，lr0=.001，betas=(.937,.999)，eps=1e-8；weight组wd=.0005，BN/bias组0|
|累计与预算|nbs64→accumulate8；目标每组10次成功更新；上限160个micro；不额外将micro loss除以8，遵守原生损失/累计口径|
|增强|Mosaic1、HSV .015/.7/.4、translate .1、scale .5、fliplr .5；degrees/flipud/mixup/cutmix/copy_paste/multi_scale均0；原生LetterBox、Format等保留|
|受控差异|固定LR、warmup0、cos_lrFalse、lrf1、close_mosaic0；setup的epochs20仅构造占位，没有执行20轮epoch训练；无早停/模型选择/精度评估|
|AMP|FP16 autocast、原生GradScaler构造；使用本地Train输入的检测结果AMP预检，见下节|
|EMA规则|计划只在成功scaler更新后更新EMA；与原生attempt后无条件EMA.update不同，实际因失败未调用EMA.update|
|编排隔离|每variant独立trainer/run；严格串行；最终三组初始化student/projector/teacher state哈希逐项相同|

相同配置、种子及初始化得到证实；**三组增强batch逐tensor哈希的一致性未形成落盘证据**：A2未成功返回，主编排没有得到reference供A3/A4比较，`batches.jsonl`在失败前未写出。不能把脚本计划执行的对比当作已经通过。

## 5 实际尝试、AMP检查与中止证据

|尝试（UTC目录时间）|到达阶段|结果|
|---|---|---|
|`074930Z`|本地AMP预检|最初额外要求全部稠密坐标误差满足自定义界限，失败；没有优化|
|`075145Z`|显式one-to-many预检|确认原输出已为one-to-many；相同自定义稠密坐标门槛仍失败，没有优化|
|`075437Z`|本地检测结果AMP预检→真实loader→首次训练前向|预检通过；A2/A3/A4均触发`teacher decoding produced reversed xyxy boxes`，立即中止各自运行|

前两次编排错误的记录、配置、代码快照和日志完整保留。最初把问题猜测为分支选择并不成立。随后核查原生`check_amp`实际比较的是NMS后检测结果，并未要求全部8400个稠密框逐项满足上述自定义界限，因此改为本地“原生风格检测结果比较”。这是检查口径修正，不是关闭FR-KD异常检查；失败的稠密误差记录仍保留。该本地检查使用固定本地模型和Train两图，不等于原生bus资产/下载模型检查原样通过。

最终本地AMP预检：640输入、conf=.25、NMS IoU=.7、allclose atol=.5/rtol=1e-5。学生FP32/AMP检测数均[0,0]，属于空结果一致，不能证明非空检测精度一致；教师均[1,1]，检测tensor最大绝对误差0.01849365234375。稠密坐标最大差分别为学生7.68133544921875、教师4.260986328125；没有将其解释为全部稠密回归通过。模型state_dict检查前后相同。

最终三组共同调用链：`integration_run.py`→`frkd/model.py:74`→`decode_teacher_boxes`→`frkd/functional.py:160`。现有断言检查所有dense位置是否`x2<x1`或`y2<y1`，在构建GT支持和q之前触发。A2也为诊断调用同一解码路径，因而同样失败。当前reg_max=1的DFL模块为Identity，原始距离没有softmax/正值保证；不能仅根据“四方向距离”名称假定全部背景位置均为有效正面积框。真实反向框的位置、数量及FP32/AMP独立诊断另存，不能凭异常文字先归因为AMP或背景。

|最终组|真实前向尝试|完整micro/Backward|optimizer尝试|成功更新/目标|AMP跳步|
|---|---:|---:|---:|---:|---:|
|A2|1|0 / 0|0|0 / 10|0（无step尝试）|
|A3|1|0 / 0|0|0 / 10|0（无step尝试）|
|A4|1|0 / 0|0|0 / 10|0（无step尝试）|

`progress.json`的micro是在成功前向与反向后计数；其0不意味着没有取真实batch或没有尝试前向。异常不是GradScaler overflow，不能算AMP跳步。运行脚本捕获失败后会写`status=failed`但原版本进程退出码仍为0；本轮判定依据结果JSON和异常而非shell退出码，此自动化接口也需在未来修正。

## 6 可靠性、梯度与性能：缺测说明

实际训练未到达逐层`level_loss`，没有完整batch诊断行。因此三组P3/P4/P5的Z、Q、rho、覆盖面积、有效位置、KD loss及KD/检测梯度的训练批次均值/中位数/P5/P95/最小/最大均为**未测（null，观测数0）**。不能填0表示“可靠性极低”，不能引用合成输入的rho代替真实Train结果。

尚不能从训练统计回答普遍低rho、极小球q接近0、高分类错定位比例、A3相对A2的损失/梯度衰减程度、A3/A4真实有效质量差、某尺度是否失去贡献等问题。下列独立教师诊断提供局部观察，不能当作已执行FR-KD损失或短程训练统计。

训练路径的空GT batch计数为0次已完成观测，不证明负样本机制通过；16张无球图已复制，但独立全负batch的KD=0/检测负监督/梯度检查原计划在优化后执行，未到达。教师冻结源码、eval模式及初始化可审查，真实反传时教师无梯度、学生/投影有梯度和实际更新尚无本轮证据。

未获得各组训练峰值显存、成功优化步耗时、完整FR-KD质量计算耗时、训练期CPU/GPU同步占比、数据瓶颈及显存随步增长曲线。不能将setup的内存、一次teacher-only诊断或loader扫描带宽解释成训练性能。`functional.py`中的逐GT循环与`bool(tensor...)`存在同步风险，仅能列为源码层面的待测风险；后续可在保持公式与检查的前提下测量批量几何计算、合并校验/减少往返的方案，本轮没有重写核心。

### 6.1 失败后的独立教师诊断

证据：`runs/failure_diagnostics_20261027T081514Z/failure_diagnostics.json`及同目录`reconstructed_batch.pt`、四张Train诊断PNG。采用原配置、同初始化与iterator/seed流程重建第一个增强batch，8图、18个增强GT，7图有球、1图无球；按当前增强GT的d640计<16为5框、[16,32)为5框、[32,96)为8框。原失败batch哈希未落盘，因此这里只称同配置重建，不能宣称与原batch逐字节重放一致。

该独立诊断构造原生setup后仅执行教师no_grad前向；没有训练loss、backward或optimizer.step。其setup局部AMP开关只用于构造，不重做AMP准入判断，已有准入记录引用075437Z，不能把返回True当成新的预检证据。首次诊断脚本因`preprocess_batch`原地将GT搬到CUDA、哈希代码未全部转回CPU而失败，记录保留于`failure_diagnostics_20261027T081434Z`；仅修复新增诊断脚本的哈希设备转换后重建，没有修改FR-KD或重新尝试优化。

独立官方`dist2bbox/make_anchors`像素xyxy与native `Detect._get_decode_boxes`（按其声明的xywh代数转换）一致，FP32最大差6.1035e-5，AMP最大差0。两个模式都复现同一严格异常。各模式都仅P5的3200个位置中有1个反向框，P3的51200、P4的12800个位置均无反向框；全部GT支持位置的教师框均有序。这个案例支持“与AMP无关的全dense有效性契约过严”，不能据此保证整个Train都只有背景无效框。

具体例证为增强图6、P5位置386（网格x=6/y=19、anchor=(208,624)）：FP32 raw ltrb=(-0.275422,0.270800,0.127617,2.779483)，l+r=-0.147805；解码框=(216.81349,615.33441,212.08374,712.94348)，宽=-4.72975像素。该位置M=0、分类响应a=3.72983e-8。AMP也为负宽；没有交换端点、裁剪或将其替换成合法框。

下表是**重建batch的解析前景诊断**。因其全部支持位置合法，known-valid Q覆盖了全部前景，Q/Z可精确计算；实际模型损失仍被另一背景位置的断言阻断，机器记录`actual_executed_rho=null`。M面积总量按网格面积单位计，三层分别338.016558、84.504140、21.126035。

|层|GT支持位置|AMP Z|AMP解析Q|AMP解析Q/Z|FP32解析Q/Z|支持处反向框|
|---|---:|---:|---:|---:|---:|---:|
|P3|475|9.034281674|8.103793113|0.897005|0.896830|0|
|P4|162|5.661755320|5.228026249|0.923393|0.923438|0|
|P5|68|2.205680e-6|3.232346e-7|0.146546|0.146410|0|

AMP支持位置q的均值/中位数/P5/P95/最小/最大分别为：P3 0.649150/0.746092/0.144374/0.969452/0.022213/0.989060；P4 0.695216/0.836870/0.219209/0.974949/0.120226/0.989822；P5 0.089778/0.056233/0.0000767/0.242810/0/0.511270。它们是同一batch内空间位置的统计，不能当作跨batch重复实验的分位数。

增强图0的4个球均约d640=11.883，AMP图级解析rho在P3/P4/P5为0.841707/0.706004/0.004799；存在值得复验的极小球粗尺度质量衰减迹象。P5的解析前景质量Q及Q/Z非零，实际KD损失/梯度贡献仍缺测；Z很低本身不足以推出KD贡献很低，因为式(6)仍按Z归一化。没有特征误差、KD loss和梯度，不能断言A3最终损失比例、训练退化或精度损失。

无球增强图5在三层均M=Z=Q=0，前景rho均null；这是解析几何事实，不是已完成全负batch反向监督的证据。逐图及按增强框d640的后处理统计仅引用存档的GT/教师输出，不继承源图的Small/Occluded/Blurred标签；相邻Mosaic副本或同一网格在多个GT组内的重复观察不视为独立样本。

`subgroup_diagnostics.json`仅用上述存档在CPU重算原式(4)(5)，逐层断言M一致且所有支持教师框合法。对每个GT取其支持内global q的均值，再按尺寸对GT等权求均值，AMP结果如下；这不是Ma加权rho，也不是检测指标。

|增强d640组|框观察数|P3每框q均值的组均值|P4|P5|
|---|---:|---:|---:|---:|
|<16|5|0.771584|0.548755|0.004543|
|[16,32)|5|0.836054|0.727771|0.014147|
|[32,96)|8|0.652856|0.703211|0.098968|
|≥96|0|未测|未测|未测|

完整每框、覆盖M_j加权q、合并支持位置与分位数见JSON。5个极小框中4个来自同一Mosaic重复内容，因此这些观察只提示需要检查小球P5抑制，不能视为5个独立极小球样本的总体估计。7张有球增强图的解析rho均值/中位数分别为P3 0.855453/0.926457、P4 0.904905/0.942301、P5 0.118963/0.082156；无球图在统计中排除null而非置零。

诊断单次FP32教师前向49.58ms、AMP1488.89ms，解码加分类8.94/3.12ms；没有暖机/重复测量，AMP首次调用可能含初始化开销，不能用来比较模式性能。诊断峰值allocated约534.05/388.05MiB、reserved均812MiB，包含setup对象，不能替代三组训练峰值。一次严格解码的CPU profile记录20次`aten::item`及20次`_local_scalar_dense`（嵌套事件，不相加当40次独立同步），前者累计约0.554ms；它在几何断言处停止，不能解释成完整FR-KD循环同步成本。

## 7 EMA、checkpoint与普通学生导出

|对象/能力|本轮实证|边界|
|---|---|---|
|GradScaler构造、AMP启用|通过setup与本地预检|未验证真实反传/overflow/成功更新|
|EMA构造|原生setup已到达|没有EMA.update实测、数值更新及教师排除的运行验收|
|包含训练包装的checkpoint保存|未到达，未生成训练后checkpoint|不得以旧合成pickle测试冒充通过|
|普通nano学生保存与加载|未到达|未完成训练后权重/输出一致、无教师/投影的验收|
|验证关闭KD|源码eval分支存在；本轮未运行该探针|没有调用Val/Test，不声称新验证通过|
|完整resume|明确不支持，保护拒绝保留|普通学生、pickle、训练包装序列化均不能证明optimizer/GradScaler/EMA/RNG/loader进度可恢复|

没有生成`best.pt`，没有选取“最佳”短程权重。工程快照代码虽已准备但未执行；源码能力与运行证据分别记录。完整resume仍是长训练前工程缺口，不能绕开保护用原生resume将FR包装重建为原生KD。

首次前向失败前学生训练模式可能已更新BN缓冲，不能把“optimizer更新0”解释成内存模型所有状态都不变。本轮未导出、复用失败学生；下一组重新加载源init并记录相同完整初始state哈希，失败状态未传入其他组或原权重。

## 8 保护结果与正式实验结论

保护核验以`integration_guard_after.json`为准：56903项既有内容SHA逐项对比，38723项原数据文件库存stat对比，64张Train的128个图像/标签源与副本对比。SHA保护集合不包含Val/Test图像/标签内容；它们仅作库存stat核对。未纳入前快照的既有`.pyc`不声称已逐字节保护，其早于快照的时间证据单列，不误报为本轮新增。

新增脚本、数据副本、运行缓存、日志、诊断与报告均位于E09。论文、原生库、E01/E05/E06/E07、原始划分/图片/标签/权重按快照保护；未执行Git commit/push。

当前**不能安全进入正式A0～A4公平训练**。最优先的下一项工作是明确并审查reg_max=1有限但无效教师几何的处理契约，先用本轮真实失败batch建立回归测试，再单独授权修改实现并复跑完全相同的短程验收；不能直接关闭断言继续100轮。候选方向如仅对真实支持位置要求几何有效、对无效预测定义质量0、让A2不依赖未使用的定位诊断，均只是后续讨论方案，本轮未实施，选择应明确其对式(5)与异常检测语义的影响。

随后必须补齐成功更新/AMP跳步/梯度、rho与尺寸分布、A3/A4质量一致、全负batch、EMA/导出/checkpoint、完整恢复、性能稳定性及A0/A1同预算编排。没有依据宣称FR-KD有效、极小球已被过度抑制或论文新颖性得到验证。
