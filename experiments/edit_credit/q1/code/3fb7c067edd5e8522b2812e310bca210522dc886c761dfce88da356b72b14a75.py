import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(X1, W1, Out, ROWS: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    colmask = offs < N
    x1 = tl.load(X1 + offs, mask=colmask, other=0.0)
    for r in range(0, ROWS, BLOCK):
        row = r + tl.arange(0, BLOCK)
        rowmask = row < ROWS
        idx = row[:, None] * N + offs[None, :]
        m = rowmask[:, None] & colmask[None, :]
        w1 = tl.load(W1 + idx, mask=m, other=0.0)
        res = tl.where(x1[None, :] != 0, 1.0, w1)
        tl.store(Out + idx, res, mask=m)


@triton.jit
def _sub_kernel(X2, W2, Out, ROWS: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    colmask = offs < N
    x2 = tl.load(X2 + offs, mask=colmask, other=0.0)
    for r in range(0, ROWS, BLOCK):
        row = r + tl.arange(0, BLOCK)
        rowmask = row < ROWS
        idx = row[:, None] * N + offs[None, :]
        m = rowmask[:, None] & colmask[None, :]
        w2 = tl.load(W2 + idx, mask=m, other=0.0)
        tl.store(Out + idx, x2[None, :] - w2, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))

    def forward(self, x1, x2):
        rows1 = self.weight_1.shape[0]
        n1 = x1.numel()
        rows2 = self.weight_2.shape[0]
        n2 = x2.numel()
        out1 = torch.empty(self.weight_1.shape, device=x1.device, dtype=x1.dtype)
        out2 = torch.empty(self.weight_2.shape, device=x2.device, dtype=x2.dtype)
        _logical_or_kernel[(1,)](x1, self.weight_1, out1, ROWS=rows1, N=n1, BLOCK=triton.next_power_of_2(n1))
        _sub_kernel[(1,)](x2, self.weight_2, out2, ROWS=rows2, N=n2, BLOCK=triton.next_power_of_2(n2))
        return out1, out2
