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
        # acos via Newton iteration on f(t)=sin(t)-x, f'(t)=cos(t).
        # Initial guess: acos(x) ~ pi/2 - x (linear around 0), clamped to [0, pi].
        pi = 3.14159265358979323846
        pi2 = 1.57079632679489661923
        t = pi2 - x
        t = tl.maximum(0.0, tl.minimum(pi, t))
        for _ in tl.static_range(10):
            s = tl.sin(t)
            c = tl.cos(t)
            t = t - (s - x) / c
        y = tl.math.tanh(t)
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
