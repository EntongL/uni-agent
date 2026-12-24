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
        x = tl.where(x > 1.0, 1.0, tl.where(x < -1.0, -1.0, x))
        # acos(x) = 2*atan(r),  r = s / (1 + x),  s = sqrt(1 - x^2) in [0,1].
        s = tl.sqrt(tl.maximum(0.0, 1.0 - x * x))
        r = s / (1.0 + x)
        # atan(r) = 0.5*(log(1+r) - log(1-r)),  r in [0,1].
        a = 2.0 * (0.5 * (tl.log(1.0 + r) - tl.log(1.0 - r)))
        # tanh(a) = (e^{2a} - 1) / (e^{2a} + 1),  a = acos(x) in [0, pi].
        e = tl.exp(2.0 * a)
        y = (e - 1.0) / (e + 1.0)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _acos_tanh_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
