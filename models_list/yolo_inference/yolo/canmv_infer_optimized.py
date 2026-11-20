"""Run the optimized uint8-NCHW K230 model on one original-resolution JPG."""
import gc
import image
import nncase_runtime as nn
import struct
import ulab.numpy as np

KMODEL = globals().get("KMODEL", "/sdcard/yolo11_multitask_384x288_uint8_nchw.kmodel")
IMAGE = globals().get("IMAGE", "/sdcard/eval_ball_goalpost_line.jpg")
RESULT = globals().get("RESULT", "/sdcard/eval_ball_goalpost_line_optimized_result.jpg")
DET_RAW = globals().get("DET_RAW", "/sdcard/eval_ball_goalpost_line_optimized_detections.bin")
SEG_RAW = globals().get("SEG_RAW", "/sdcard/eval_ball_goalpost_line_optimized_seg_logits.bin")
H, W = 288, 384
LABELS = ("ball", "robot", "goalpost")
CONF = 0.25

def write_f32(path, values):
    flat = values.reshape(-1); raw = bytearray(len(flat) * 4)
    for i in range(len(flat)): struct.pack_into("<f", raw, i * 4, float(flat[i]))
    with open(path, "wb") as f: f.write(raw)
    del flat, raw

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1); aa=(a[2]-a[0])*(a[3]-a[1]); ab=(b[2]-b[0])*(b[3]-b[1])
    return inter / (aa + ab - inter + 1e-6)

def decode(pred, sw, sh):
    sx, sy = sw / W, sh / H; out=[]
    for i in range(pred.shape[1]):
        cls=int(np.argmax(pred[4:, i])); score=float(pred[4+cls, i])
        if score < CONF: continue
        cx,cy,bw,bh=pred[:4,i]*[sx,sy,sx,sy]
        out.append((cls,score,[max(0,cx-bw/2),max(0,cy-bh/2),min(sw,cx+bw/2),min(sh,cy+bh/2)]))
    kept=[]
    for cls in range(3):
        items=sorted([x for x in out if x[0]==cls],key=lambda x:x[1],reverse=True)
        while items:
            cur=items.pop(0); kept.append(cur); items=[x for x in items if iou(cur[2],x[2])<0.45]
    return sorted(kept,key=lambda x:x[1],reverse=True)[:50]

def main():
    src=image.Image(IMAGE).to_rgb888(); sw,sh=src.width(),src.height(); hwc=src.to_numpy_ref()
    flat=hwc.reshape((sh*sw,3)).transpose(); chw=flat.copy().reshape((3,sh,sw))
    ai=nn.ai2d(); ai.set_dtype(nn.ai2d_format.NCHW_FMT,nn.ai2d_format.NCHW_FMT,np.uint8,np.uint8)
    ai.set_resize_param(True,nn.interp_method.tf_bilinear,nn.interp_mode.half_pixel)
    builder=ai.build([1,3,sh,sw],[1,3,H,W]); inp=nn.from_numpy(chw.reshape((1,3,sh,sw)))
    u8=np.zeros((1,3,H,W),dtype=np.uint8); ut=nn.from_numpy(u8); builder.run(inp,ut); k_in=nn.from_numpy(ut.to_numpy())
    del hwc,flat,chw,ai,inp,u8,ut,builder; gc.collect()
    k=nn.kpu(); k.load_kmodel(KMODEL); k.set_input_tensor(0,k_in); k.run()
    det=k.get_output_tensor(0).to_numpy(); seg=k.get_output_tensor(1).to_numpy(); write_f32(DET_RAW,det); write_f32(SEG_RAW,seg)
    print('image',sw,sh,'optimized input prepared')
    print('det_scores',[(LABELS[i],float(np.max(det[0,4+i]))) for i in range(3)])
    det_for_decode = det[0] if len(det.shape) == 3 else det
    res=decode(det_for_decode,sw,sh); print('detections',len(res));
    result=src.copy(); colors=((255,50,50),(50,255,50),(50,120,255))
    for cls,score,b in res:
        x1,y1,x2,y2=[int(round(v)) for v in b]; result.draw_rectangle(x1,y1,x2-x1,y2-y1,color=colors[cls],thickness=16); result.draw_string_advanced(x1,max(0,y1-80),72,'%s %.3f'%(LABELS[cls],score),color=colors[cls]); print(LABELS[cls],score,b)
    plane=seg[0,0].reshape(-1); mask=bytearray(W*H); pos=0
    for i in range(len(mask)):
        if float(plane[i])>0: mask[i]=255; pos+=1
    with open(RESULT.replace('.jpg','_white_line.pgm'),'wb') as f: f.write(('P5\n%d %d\n255\n'%(W,H)).encode()); f.write(mask)
    result.to_jpeg().save(RESULT); print('white_line_pixels',pos,'/',W*H); print('result',RESULT)
    del det,seg,k,k_in,result,src; gc.collect(); nn.shrink_memory_pool()

if __name__=='__main__': main()
