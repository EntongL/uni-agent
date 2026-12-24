import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_kernel(x_ptr, o_ptr, N, s, B: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    m = offs < N
    v = tl.load(x_ptr + offs, mask=m, other=0.0) + s
    tl.store(o_ptr + offs, v, mask=m)


@triton.jit
def _k1(x_ptr, y_ptr, nbins, mn, mx):
    offs = tl.arange(0, 256)
    for b in tl.static_range(nbins):
        x = tl.load(x_ptr + offs)
        y = tl.where(x == b, 1, 0)
        c = tl.sum(y)
        tl.store(y_ptr + b, c)


@triton.jit
def _k2(x_ptr, y_ptr, nbins, mn, mx):
    offs = tl.arange(0, 256)
    for b in tl.static_range(nbins):
        x = tl.load(x_ptr + offs)
        y = tl.where(x == b, 1, 0)
        c = tl.sum(y)
        tl.store(y_ptr + b, c)


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        N = int(x.numel())
        bins = 10
        mn = 0.0
        mx = 1.0
        s = self.add_scalar
        xc = x.contiguous()
        xs = torch.empty_like(xc)
        _add_kernel[(triton.cdiv(N, 1024),)](xc, xs, N, s, B=1024)
        out = torch.zeros(bins, dtype=torch.int64, device=x.device)
        flat = xs.view(-1)
        nblk = (N + 255) // 256
        for base in range(0, nblk):
            ch = flat[base * 256: base * 256 + 256]
            _k1[(1,)](ch, out, bins, mn, mx)
        for base in range(0, nblk):
            ch = flat[base * 256: base * 256 + 256]
            _k2[(1,)](ch, out, bins, mn, mx)
        return out
