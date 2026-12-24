import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_histc_single(x_ptr, y_ptr, N, s, BLOCK_SIZE: tl.constexpr):
    nbins: tl.constexpr = 10
    mn: tl.constexpr = 0.0
    mx: tl.constexpr = 1.0
    inv: tl.constexpr = nbins / (mx - mn)
    offs = tl.arange(0, BLOCK_SIZE)
    xm = offs < N
    x = tl.load(x_ptr + offs, mask=xm, other=0.0) + s
    v = (x - mn) * inv
    v = tl.where(v < 0, 0, v)
    v = tl.where(v >= nbins, nbins - 1, v)
    ib = v.to(tl.int32)
    for b in tl.static_range(nbins):
        cnt = tl.sum(tl.where((ib == b) & xm, 1, 0))
        tl.store(y_ptr + b, cnt.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        N = int(x.numel())
        bins = 10
        xflat = x.contiguous()
        out = torch.empty(bins, dtype=torch.int64, device=x.device)
        BS = triton.next_power_of_2(max(N, 1))
        _add_histc_single[(1,)](xflat, out, N, self.add_scalar, BLOCK_SIZE=BS)
        return out
