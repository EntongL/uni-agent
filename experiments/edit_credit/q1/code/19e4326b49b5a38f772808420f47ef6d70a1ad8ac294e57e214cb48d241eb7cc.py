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
        # acos(x) = 2 * atan2(sqrt(1 - x^2), 1 + x)
        one_minus_x2 = tl.maximum(1.0 - x * x, 0.0)
        y = 2.0 * tl.math.atan2(tl.sqrt(one_minus_x2), 1.0 + x)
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
