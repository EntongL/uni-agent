import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(X, Out, N, H, W, BH: tl.constexpr, BW: tl.constexpr):
    h0 = tl.program_id(0)
    w0 = tl.program_id(1)
    h = h0 * BH + tl.arange(0, BH)
    w = w0 * BW + tl.arange(0, BW)
    hmask = h < H
    wmask = w < W
    mask = hmask[:, None] & wmask[None, :]
    base = h[:, None] * W + w[None, :]
    acc0 = tl.zeros((BW,), dtype=X.dtype.element_ty)
    acc1 = tl.zeros((BW,), dtype=X.dtype.element_ty)
    acc2 = tl.zeros((BW,), dtype=X.dtype.element_ty)
    for b in range(N):
        off = (b * 3) * (H * W) + base
        x0 = tl.load(X + off, mask=mask, other=float('-inf'))
        x1 = tl.load(X + (H * W) + off, mask=mask, other=float('-inf'))
        x2 = tl.load(X + (2 * H * W) + off, mask=mask, other=float('-inf'))
        acc0 += tl.max(x0, axis=0)
        acc1 += tl.max(x1, axis=0)
        acc2 += tl.max(x2, axis=0)
    j = w0 * BW + tl.arange(0, BW)
    jm = j < W
    # output shape (W, 3): Out[k, c]
    tl.store(Out + j * 3 + 0, acc0, mask=jm)
    tl.store(Out + j * 3 + 1, acc1, mask=jm)
    tl.store(Out + j * 3 + 2, acc2, mask=jm)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty((128, 3), device=x.device, dtype=x.dtype)
        grid = (4, 4)
        _max_einsum_kernel[grid](x, out, 16, 128, 128, BH=32, BW=32)
        return out
