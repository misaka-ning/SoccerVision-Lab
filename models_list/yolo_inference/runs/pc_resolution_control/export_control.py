import sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'yolo'))
from export_multitask import YOLO11MultiTask,ExportWrapper
torch.set_num_threads(4)
c=torch.load(ROOT/'runs/yolo_total100/yolo11_multitask.pt',map_location='cpu',weights_only=False)
m=YOLO11MultiTask(ROOT/'yolo/yolo11n.pt',device='cpu').eval();m.load_state_dict(c['model'],strict=True);wrapper=ExportWrapper(m).eval()
for w in [384,512]:
 path=OUT/('yolo_384x384.onnx' if w==384 else 'yolo_512x384_verified.onnx')
 torch.onnx.export(wrapper,torch.zeros(1,3,384,w),path,input_names=['images'],output_names=['detections','white_line_logits'],opset_version=17,do_constant_folding=True,dynamo=False)
 print('EXPORTED',w,path.stat().st_size,flush=True)
