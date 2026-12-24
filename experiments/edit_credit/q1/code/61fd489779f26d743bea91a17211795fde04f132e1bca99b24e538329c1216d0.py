import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _op(xp, op, K, s, BLK: tl.constexpr):
    r = tl.program_id(0)
    off = tl.arange(0, BLK)
    m = off < K
    v = tl.load(xp + off * s + r, mask=m)
    mu = tl.sum(v, 0) / K
    dd = v - mu
    ss = tl.sum(dd * dd, 0)
    res = tl.sin(tl.sqrt(ss / (K - 1)))
    tl.store(op + r, res)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        if self.dim == 0:
            K, R = x.shape[0], x.shape[1]
            s = x.stride(0)
        else:
            R, K = x.shape[0], x.shape[1]
            s = x.stride(1)
        out = torch.empty((R,), device=x.device, dtype=x.dtype)
        _op[(R,)](x, out, K, s, BLK=triton.next_power_of_2(K))
        return out
