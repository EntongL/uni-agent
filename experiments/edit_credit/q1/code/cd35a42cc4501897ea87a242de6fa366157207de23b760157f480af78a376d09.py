import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        x = tl.where(x > 1.0, 1.0, x)
        x = tl.where(x < -1.0, -1.0, x)
        # acos(x) = pi/2 - asin(x); use atan2(sqrt(1-x^2), x) for acos
        one_minus = tl.maximum(0.0, 1.0 - x * x)
        s = tl.sqrt(one_minus)
        y = tl.math.atan2(s, x)
        y = tl.math.tanh(y)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x = x.contiguous()
        out = out.contiguous()
        BLOCK = 1024
        grid = (256,)
        _acos_tanh_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
