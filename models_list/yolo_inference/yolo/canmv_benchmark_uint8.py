import gc
import image
import nncase_runtime as nn
import time
import ulab.numpy as np

KMODEL = globals().get("KMODEL", "/sdcard/yolo11_multitask_384x288_uint8_nchw.kmodel")
IMAGE = "/sdcard/eval_ball_goalpost_line.jpg"
H, W = 288, 384
WARMUP, N = 5, 30

def stats(v):
    v = sorted(v); m = sum(v) / len(v)
    return {"n": len(v), "mean_ms": m/1000, "min_ms": v[0]/1000, "max_ms": v[-1]/1000, "p90_ms": v[int(len(v)*.9)-1]/1000, "fps": 1e6/m}

def main():
    src = image.Image(IMAGE).to_rgb888(); sw, sh = src.width(), src.height()
    arr = src.to_numpy_ref(); flat = arr.reshape((sh*sw,3)).transpose(); chw = flat.copy().reshape((3,sh,sw))
    ai = nn.ai2d(); ai.set_dtype(nn.ai2d_format.NCHW_FMT, nn.ai2d_format.NCHW_FMT, np.uint8, np.uint8)
    ai.set_resize_param(True, nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
    builder = ai.build([1,3,sh,sw], [1,3,H,W])
    inp = nn.from_numpy(chw.reshape((1,3,sh,sw))); out = np.zeros((1,3,H,W),dtype=np.uint8); out_t=nn.from_numpy(out)
    builder.run(inp,out_t)
    k = nn.kpu(); k.load_kmodel(KMODEL); kt = nn.from_numpy(out_t.to_numpy())
    for _ in range(WARMUP): k.set_input_tensor(0,kt); k.run()
    times=[]
    for _ in range(N):
        k.set_input_tensor(0,kt); t0=time.ticks_us(); k.run();
        for i in range(k.outputs_size()):
            z=k.get_output_tensor(i).to_numpy(); del z
        times.append(time.ticks_diff(time.ticks_us(),t0))
    full=[]
    for _ in range(N):
        t0=time.ticks_us(); builder.run(inp,out_t); kt2=nn.from_numpy(out_t.to_numpy()); k.set_input_tensor(0,kt2); k.run();
        for i in range(k.outputs_size()): z=k.get_output_tensor(i).to_numpy(); del z
        full.append(time.ticks_diff(time.ticks_us(),t0)); del kt2
    print('RESULT embedded_uint8_kpu',stats(times)); print('RESULT ai2d_plus_embedded_uint8_kpu',stats(full))
    del k,kt,inp,out_t,builder,ai,src,arr,flat,chw,out; gc.collect(); nn.shrink_memory_pool()

if __name__ == '__main__': main()
