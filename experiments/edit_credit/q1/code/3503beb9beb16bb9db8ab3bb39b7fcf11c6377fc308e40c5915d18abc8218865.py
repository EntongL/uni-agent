import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_sin_kernel(x_ptr, o_ptr, n, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * n
    offs = base + tl.arange(0, BLOCK_SIZE)
    vals = tl.load(x_ptr + offs)
    mean = tl.sum(vals) / n
    d = vals - mean
    var = tl.sum(d * d) / (n - 1)
    s = tl.sqrt(var)
    tl.store(o_ptr + base, tl.sin(s))


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, dim=None):
        super().__init__()
        if dim is None:
            dim = 0
        self.dim = int(dim)

    def forward(self, x):
        x = x.contiguous()
        D = self.dim
        nd = x.dim()
        shape = list(x.shape)
        if D < 0:
            D += nd
        if D == 0:
            M = shape[0]
            n = shape[1]
            x2d = x.view(M, n)
            out2d = torch.empty((M,), device=x.device, dtype=x.dtype)
        else:
            n = shape[D]
            x2d = x.view(-1, n)
            M = x2d.shape[0]
            out2d = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = _next_pow2(n)
        _std_sin_kernel[(M,)](x2d, out2d, n, BLOCK_SIZE=BLOCK_SIZE)
        if D == 0:
            return out2d
        return out2d.view(shape[:D] + shape[D + 1:])
