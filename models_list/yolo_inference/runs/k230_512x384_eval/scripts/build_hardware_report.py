"""Build the continuation report from saved artifacts only."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'runs/k230_512x384_eval'
r=json.loads((OUT/'hardware_results.json').read_text())
log=(OUT/'logs/hardware_session.log').read_text()
bench={}; current=None; stability=[]
for line in log.splitlines():
    if line.startswith('BENCHMARK '):
        _,w,h=line.split(); current=w+'x'+h; bench[current]={}
    elif line.startswith('RESULT '):
        _,name,data=line.split(' ',2); bench[current][name]=ast.literal_eval(data)
    elif line.startswith('STABILITY '):
        stability.append(list(map(int,line.split()[1:])))
(OUT/'camera_benchmark_results.json').write_text(json.dumps({'benchmarks':bench,'stability_samples':stability},indent=2))

rows={(x['size'],'robot' if 'HD1080' in x['image'] else 'field'):x for x in r['samples']}
def metric(size,name):
    for key in ['field','robot']:
        for m in rows[size,key]['k230']['detection_metrics']['matches']:
            if m['label']==name:return m['iou']
def seg(size,name):return rows[size,'field']['k230']['segmentation_metrics'][name]

s=['# K230 512×384 推理测试报告','',
'日期：2026-09-17。已复用已有模型及 PC／nncase 模拟器结果，补齐两尺寸硬件相同输入测试、真实相机测速、512×384 短时稳定性测试。JPEG／AI2D 完成情况见下文。','',
'## 结论','',
'- 512×384 相机采集→KPU→两路输出复制实测 **29.79 FPS**，纯 KPU **31.63 FPS**；达到“接近 30 FPS”的目标，但不能宣称每帧延迟均小于 33.33 ms。此链路不含 CPU 检测解码/NMS、mask 后处理、OSD 绘制和显示提交。',
'- 相同输入下，白线 IoU 从 **0.6271 提升至 0.6932**，Dice 从 **0.7708 提升至 0.8188**；门柱、机器人框 IoU 提升，足球略降。只有两张样本，不代表验证集 AP。',
'- 四组硬件输出与模拟器基本一致：仅 512×384 机器人检测张量有 1 个数值不同，最终框和置信度不变；所有分割 logits 均逐元素一致。这里的白线 FP32／INT8 差距已存在于量化模拟阶段，未发现额外的硬件分割误差。',
'- 512×384 连续 2,000 帧完成，68.2 秒，约 29.33 FPS（含定期 GC 与日志），无运行异常；这只是短时稳定性证据，不是长时间验收。','',
'## 同轮硬件比较','',
'| 项目 | 384×288 | 512×384 | 变化 |','|---|---:|---:|---:|']
entries=[('KModel 大小（bytes）',3067160,3176120,0)]
for title,key in [('纯 KPU FPS','pure_kpu'),('相机+KPU+输出 FPS','camera_plus_kpu_output_copy')]:
    entries.append((title,bench['384x288'][key]['fps'],bench['512x384'][key]['fps'],2))
for label in ['ball','goalpost','robot']:
    entries.append((label+' 框 IoU',metric('384x288',label),metric('512x384',label),4))
for name in ['iou','dice','pixel_accuracy']:
    entries.append(('白线 '+name,seg('384x288',name),seg('512x384',name),4))
for title,a,b,n in entries:s.append(f'| {title} | {a:.{n}f} | {b:.{n}f} | {b-a:+.{n}f} |')
s+=['| 内存/稳定性 | 100 帧计时完成 | 100 帧计时+2,000 帧连续运行完成 | 整机峰值未测得，见资源说明 |','',
'历史任务基线 49.29／42.69 FPS 仅作参考，上表全部采用本轮重测速度。','',
'## 相机计时明细','',
'摄像头日志确认 `gc2093_csi2`，原生 `1920x1080@60`；RGBP888 通道形状分别为 `(3,288,384)` 和 `(3,384,512)`。每尺寸预热 10 帧，计时 100 帧；另有 100 次采集预运行。使用原有 PipeLine 的 `fps=60` 与 `display_mode=virt`，未修改驱动。','',
'| 尺寸 | 阶段 | mean ms | min ms | max ms | P50 ms | P90 ms | FPS |','|---|---|---:|---:|---:|---:|---:|---:|']
for size,values in bench.items():
    for name,b in values.items():s.append('| '+size+' | '+name+' | '+' | '.join(f'{b[k]:.3f}' for k in ['mean_ms','min_ms','max_ms','p50_ms','p90_ms','fps'])+' |')
s+=['','snapshot 的 FPS 是缓冲帧获取 API 平均耗时的倒数，**不是传感器帧率**；未测曝光至结果的端到端延迟。虚拟显示初始化与相机显示通道绑定由已有 PipeLine 完成，计时中未绘制 OSD、未调用显示提交；实际显示应用需要另测。','',
'## 相同输入精度与硬件一致性','',
'严格复用原 `input_uint8_nchw.bin`：PIL RGB bilinear direct resize；FP32 `/255`，KModel uint8 NCHW、模型内预处理。置信度 0.25、类别内 NMS IoU 0.45、白线 logits > 0。框映射回原图，白线真值 nearest 缩放到各输出网格，跨尺寸 mask 指标在不同网格统计。机器人样本没有白线真值，保留 null。','',
'| 尺寸 | 样本 | PC 白线 IoU / Dice | K230 白线 IoU / Dice | 模拟器→K230 检测 MAE / cosine | 分割 MAE |','|---|---|---|---|---|---:|']
for row in r['samples']:
    def sm(label):
        m=row[label]['segmentation_metrics']; return f"{m['iou']:.6f} / {m['dice']:.6f}" if m else '无真值'
    c=row['simulator_vs_k230']
    s.append(f"| {row['size']} | {'robot' if 'HD1080' in row['image'] else 'ball+goalpost'} | {sm('pc')} | {sm('k230')} | {c['detections']['mae']:.9f} / {c['detections']['cosine']:.10f} | {c['segmentation']['mae']:.1f} |")
s+=['','512×384 机器人检测张量最大绝对差为 2.0，仅 1/28,224 个元素不同；最终检测结果与模拟器相同。PC→K230 的每路 MAE/cosine、框坐标、置信度、像素准确率和逐目标 IoU 均保存在 `hardware_results.json` 及各样本 `hardware_results.json`。','',
'## JPEG→AI2D 独立检查','']
for row in r['samples']:
    if row['size']!='512x384':continue
    name=Path(row['image']).stem
    if 'pil_vs_jpeg_ai2d_input' not in row:
        s.append('- '+name+'：尚未完成。');continue
    c=row['pil_vs_jpeg_ai2d_input']; m=row['k230_jpeg_ai2d']['segmentation_metrics']
    s.append(f"- {name}：与 PC 输入像素 MAE {c['mae']:.4f}/255，max {c['max_abs']:.0f}，不同元素占比 {c['different_fraction']:.2%}；白线 "+(f"IoU {m['iou']:.6f}、Dice {m['dice']:.6f}。" if m else '无真值。'))
s+=['','该检查上传原始 JPEG，使用板端 JPEG 解码、RGB HWC→NCHW、AI2D `tf_bilinear/half_pixel`。输入差异同时包含 JPEG 解码和缩放实现差异，不能归因于 KPU。PC 严格输入和 JPEG／AI2D 结果分别保存，不混合统计。','',
'## 模型溯源、部署与资源','',
'512×384 模型直接复用既有导出／编译产物：原权重 `runs/yolo_total100/yolo11_multitask.pt`；16 张原校准样本，uint8 activation/weight、Kld，本轮未重新编译。原报告已验证重新导出的 ONNX 与已有文件哈希一致。','',
'| 文件 | 本机与板端 SHA256 |','|---|---|',
'| 512×384 uint8 NCHW KModel，3,176,120 bytes | `d2a92203de7313577d56bcfa1cb5c66e6b77238e3e1bb8f68ff2fd7131da049c` |',
'| 384×288 uint8 NCHW KModel，3,067,160 bytes | `591092f2a4a7a783dd4eb4cd982ec3ba80173f5edf6b9d0b9d96022f70ffff94` |',
'| 512×384 ONNX（仅本机） | `b39abda660e59c477b713c7ec3c28b2bd09a296dadb5a60d44e656a857f6ca2a` |','',
'部署前 `/sdcard` 可用空间 90,112,000 bytes（85.94 MiB）；上传目标 `/sdcard/yolo11_multitask_512x384_uint8_nchw.kmodel`。两版板端模型均以 4,096 字节分块 SHA256 核验。板端输入 uint8，输出 float32：512×384 为 `(1,3,384,512)`→`(1,7,4032)`、`(1,1,384,512)`；384×288 为 `(1,3,288,384)`→`(1,7,2268)`、`(1,1,288,384)`。','',
'输入 SHA256（本机与板端一致）：','']
for row in r['samples']:
    p=OUT/row['size']/Path(row['image']).stem/'input_uint8_nchw.bin'; sha=hashlib.sha256(p.read_bytes()).hexdigest()
    assert any(x.startswith('INPUT ') and x.endswith(sha) for x in log.splitlines())
    s.append(f"- {row['size']} / {p.parent.name}：`{sha}`。")
s+=['',
'资源说明：两版计时前 GC heap allocated/free 为 152,576/3,993,088 bytes；计时后为 464,352/3,681,312 bytes。512×384 稳定性测试每 200 帧 GC 后均为 159,872/3,985,792 bytes。GC 数据不覆盖 KPU、媒体缓冲区或整机物理内存，不能当作峰值内存；整机峰值与长期稳定性仍未完成。','',
'## 交付与后续','',
'- `runs/k230_512x384_eval/hardware_results.json`：复用 PC／模拟器结果并补齐硬件指标。',
'- 各尺寸／样本目录：`k230_detections.bin`、`k230_seg_logits.bin`、`k230_mask.png`、`k230_overlay.jpg`、`pc_k230_gt.jpg`；AI2D 路径文件含 `ai2d` 标记。原模拟器三栏图继续保留 `SIMULATOR` 标识。',
'- `camera_benchmark_results.json`：本轮两尺寸完整速度统计和稳定性抽样；`logs/hardware_session.log`：串口命令及板端原始日志；`logs/board_PipeLine.py`：只读回收的实际 PipeLine 源码。',
'- 串口访问均采用单次沙箱外执行，未将 `/dev` 或设备文件添加为可写目录。未修改驱动、ROS、CAN、电机、UI 节点或板端启动配置；原模型保留。','',
'下一步优先在更大的验证集确认收益，再考虑 200～500 张校准、量化配置比较、4:3 重训、阈值搜索；本轮未开展这些优化，也未重构分割头。若上线应用要求包含后处理和显示仍达到 30 FPS，需要另做实际应用计时。']
if 'BASELINE_LOAD_OK 1 2' in log:s.insert(-2,'- 测试结束后原 384×288 模型再次加载成功（1 输入、2 输出）；测试资源已释放，未设置 512×384 自动启动。')
(ROOT/'K230/512x384_推理测试报告.md').write_text('\n'.join(s)+'\n')
print('Report updated')
