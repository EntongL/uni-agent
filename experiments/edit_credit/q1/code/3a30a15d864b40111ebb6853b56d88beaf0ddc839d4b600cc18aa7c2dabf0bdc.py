import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_histc_kernel(
    x_ptr,
    h_ptr,
    N,
    mn,
    mx,
    s,
    TILE,
    BLOCK_SIZE: tl.constexpr,
):
    nbins: tl.constexpr = 10
    inv: tl.constexpr = nbins / (mx - mn)
    base = tl.program_id(0) * TILE
    nblk = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
    for off in tl.range(base, N, nblk * BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        xm = idx < N
        x = tl.load(x_ptr + idx, mask=xm, other=0.0) + s
        v = (x - mn) * inv
        v = tl.where(v < 0, 0, v)
        v = tl.where(v >= nbins, nbins - 1, v)
        ib = v.to(tl.int32)
        ib = tl.where(xm, ib, 0)
        for b in tl.static_range(nbins):
            c = tl.sum(tl.where((ib == b) & xm, 1, 0))
            tl.atomic_add(h_ptr + b, c)


@triton.jit
def _finalize_kernel(
    h_ptr,
    out_ptr,
    nbins,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < nbins
    v = tl.load(h_ptr + offs, mask=m, other=0.0)
    tl.store(out_ptr + offs, v.to(tl.int64), mask=m)


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        N = x.numel()
        bins = 10
        mn = float(0.0)
        mx = float(1.0)
        s = float(self.add_scalar)
        xflat = x.contiguous()
        hbuf = torch.zeros(bins, dtype=torch.float32, device=x.device)
        BLOCK = 1024
        ntiles = triton.cdiv(N, BLOCK)
        _add_histc_kernel[(1,)](
            xflat, hbuf, int(N), mn, mx, s, int(ntiles), BLOCK_SIZE=BLOCK
        )
        out = torch.empty(bins, dtype=torch.int64, device=x.device)
        _finalize_kernel[(1,)](hbuf, out, bins, BLOCK_SIZE=16)
        return out
