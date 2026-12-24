import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_sum_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    total = tl.zeros((), dtype=tl.float32)
    for start in range(0, numel, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        xx = tl.minimum(tl.maximum(x, -1.0), 1.0)
        # acos(x) = atan2(sqrt(1 - x*x), x); full-precision libdevice intrinsic
        y = tl.math.atan2(tl.sqrt(tl.maximum(1.0 - xx * xx, 0.0)), xx)
        total += tl.sum(y)
    tl.store(out_ptr, total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        numel = x.numel()
        out = torch.empty((), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (1,)
        _acos_sum_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out
