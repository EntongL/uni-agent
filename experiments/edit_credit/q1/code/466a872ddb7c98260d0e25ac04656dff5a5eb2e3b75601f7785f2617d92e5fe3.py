import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_tanh_kernel(X, Y, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(X + idx, mask=mask)
        # acos(x): bisect on cos over [0, pi] (cos monotonically decreasing).
        lo = tl.zeros_like(x)
        hi = tl.full((BLOCK,), 3.141592653589793, dtype=tl.float32)
        for _ in range(40):
            mid = (lo + hi) * 0.5
            c = tl.cos(mid)
            lo = tl.where(c > x, mid, lo)
            hi = tl.where(c > x, hi, mid)
        a = (lo + hi) * 0.5
        # tanh(a) = (exp(2a) - 1) / (exp(2a) + 1)
        e = tl.exp(2.0 * a)
        y = (e - 1.0) / (e + 1.0)
        tl.store(Y + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _acos_tanh_kernel[grid](x, y, n_elements, BLOCK=BLOCK)
        return y
