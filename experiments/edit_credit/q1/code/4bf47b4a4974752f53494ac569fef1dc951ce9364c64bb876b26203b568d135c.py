import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_kernel(X, Tmp, H, W, BH: tl.constexpr, BW: tl.constexpr):
    b = tl.program_id(0)
    h0 = tl.program_id(1)
    w0 = tl.program_id(2)
    h = h0 * BH + tl.arange(0, BH)
    w = w0 * BW + tl.arange(0, BW)
    mask = (h[:, None] < H) & (w[None, :] < W)
    base = (b * 3) * (H * W) + h[:, None] * W + w[None, :]
    x0 = tl.load(X + base, mask=mask, other=float('-inf'))
    x1 = tl.load(X + (H * W) + base, mask=mask, other=float('-inf'))
    x2 = tl.load(X + (2 * H * W) + base, mask=mask, other=float('-inf'))
    j = w0 * BW + tl.arange(0, BW)
    jm = j < W
    tbase = b * (3 * W)
    tl.store(Tmp + tbase + j, tl.max(x0, axis=0), mask=jm)
    tl.store(Tmp + tbase + W + j, tl.max(x1, axis=0), mask=jm)
    tl.store(Tmp + tbase + 2 * W + j, tl.max(x2, axis=0), mask=jm)


@triton.jit
def _sum_kernel(Tmp, Out, N, W, BW: tl.constexpr):
    w0 = tl.program_id(0)
    j = w0 * BW + tl.arange(0, BW)
    jm = j < W
    a0 = tl.zeros((BW,), dtype=Tmp.dtype.element_ty)
    a1 = tl.zeros((BW,), dtype=Tmp.dtype.element_ty)
    a2 = tl.zeros((BW,), dtype=Tmp.dtype.element_ty)
    for b in range(N):
        off = b * (3 * W) + j
        a0 += tl.load(Tmp + off, mask=jm, other=0)
        a1 += tl.load(Tmp + (W) + off, mask=jm, other=0)
        a2 += tl.load(Tmp + (2 * W) + off, mask=jm, other=0)
    tl.store(Out + j * 3 + 0, a0, mask=jm)
    tl.store(Out + j * 3 + 1, a1, mask=jm)
    tl.store(Out + j * 3 + 2, a2, mask=jm)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dev = x.device
        tmp = torch.empty((16, 3, 128), device=dev, dtype=x.dtype)
        out = torch.empty((128, 3), device=dev, dtype=x.dtype)
        _max_kernel[(16, 4, 4)](x, tmp, 128, 128, BH=32, BW=32)
        _sum_kernel[(4,)](tmp, out, 16, 128, BW=32)
        return out
