import gc
import image
import nncase_runtime as nn
import time
import ulab.numpy as np

KMODEL = "/sdcard/yolo11_multitask_384x288_uint8_nchw.kmodel"
IMAGE = "/sdcard/eval_ball_goalpost_line.jpg"
H, W, N = 288, 384, 30

def stat(v):
    v = sorted(v); m = sum(v)/len(v)
    return {"mean_ms":m/1000,"min_ms":v[0]/1000,"max_ms":v[-1]/1000,"fps":1e6/m}

def main():
    src=image.Image(IMAGE).to_rgb888(); sw,sh=src.width(),src.height(); a=src.to_numpy_ref(); f=a.reshape((sh*sw,3)).transpose(); chw=f.copy().reshape((3,sh,sw))
    ai=nn.ai2d(); ai.set_dtype(nn.ai2d_format.NCHW_FMT,nn.ai2d_format.NCHW_FMT,np.uint8,np.uint8); ai.set_resize_param(True,nn.interp_method.tf_bilinear,nn.interp_mode.half_pixel); b=ai.build([1,3,sh,sw],[1,3,H,W]); it=nn.from_numpy(chw.reshape((1,3,sh,sw))); u=np.zeros((1,3,H,W),dtype=np.uint8); ut=nn.from_numpy(u)
    b.run(it,ut); k=nn.kpu(); k.load_kmodel(KMODEL); kt=nn.from_numpy(ut.to_numpy())
    for _ in range(5): k.set_input_tensor(0,kt); k.run()
    run=[]; full=[]
    for _ in range(N):
        k.set_input_tensor(0,kt); t=time.ticks_us(); k.run(); run.append(time.ticks_diff(time.ticks_us(),t))
    for _ in range(N):
        t=time.ticks_us(); b.run(it,ut); kt2=nn.from_numpy(ut.to_numpy()); k.set_input_tensor(0,kt2); k.run(); full.append(time.ticks_diff(time.ticks_us(),t)); del kt2
    print('RESULT kpu_no_output_copy',stat(run)); print('RESULT ai2d_plus_kpu_no_output_copy',stat(full))
    del k,kt,it,ut,b,ai,src,a,f,chw,u; gc.collect(); nn.shrink_memory_pool()

if __name__=='__main__': main()
