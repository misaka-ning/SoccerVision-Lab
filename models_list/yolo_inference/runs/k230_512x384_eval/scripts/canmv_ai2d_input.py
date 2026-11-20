"""Decode one original JPEG and save AI2D RGB bilinear NCHW bytes."""
import gc
import os
import image
import nncase_runtime as nn
import ulab.numpy as np

source=image.Image('/sdcard/eval_512x384_source.jpg')
rgb=source.to_rgb888()
w,h=rgb.width(),rgb.height()
print('JPEG_SOURCE',w,h)
hwc=rgb.to_numpy_ref()
chw=hwc.reshape((w*h,3)).transpose().copy().reshape((1,3,h,w))
ai2d=nn.ai2d()
ai2d.set_dtype(nn.ai2d_format.NCHW_FMT,nn.ai2d_format.NCHW_FMT,np.uint8,np.uint8)
ai2d.set_resize_param(True,nn.interp_method.tf_bilinear,nn.interp_mode.half_pixel)
builder=ai2d.build([1,3,h,w],[1,3,384,512])
src=nn.from_numpy(chw)
dst=nn.from_numpy(np.zeros((1,3,384,512),dtype=np.uint8))
builder.run(src,dst)
with open('/sdcard/eval_512x384_ai2d.bin','wb') as f:
    f.write(dst.to_numpy().tobytes())
print('AI2D_DONE')
os.remove('/sdcard/eval_512x384_source.jpg')
del builder,src,dst,ai2d,chw,hwc,rgb,source
gc.collect()
nn.shrink_memory_pool()
