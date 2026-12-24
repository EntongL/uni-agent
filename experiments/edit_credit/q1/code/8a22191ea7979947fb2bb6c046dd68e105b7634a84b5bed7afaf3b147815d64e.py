import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(X1, W1, Out, N1, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N1
    x1 = tl.load(X1 + offs, mask=mask, other=0.0)
    w1 = tl.load(W1 + offs, mask=mask, other=0.0)
    res = tl.where(x1 != 0, 1.0, tl.where(w1 != 0, 1.0, 0.0))
    tl.store(Out + offs, res, mask=mask)


@triton.jit
def _sub_kernel(X2, W2, Out, N2, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N2
    x2 = tl.load(X2 + offs, mask=mask, other=0.0)
    w2 = tl.load(W2 + offs, mask=mask, other=0.0)
    tl.store(Out + offs, x2 - w2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))

    def forward(self, x1, x2):
        x1 = x1.reshape(-1)
        x2 = x2.reshape(-1)
        w1 = self.weight_1.reshape(-1)
        w2 = self.weight_2.reshape(-1)
        out1 = torch.empty_like(x1)
        out2 = torch.empty_like(x2)
        _logical_or_kernel[(1,)](x1, w1, out1, x1.numel(), BLOCK=32)
        _sub_kernel[(1,)](x2, w2, out2, x2.numel(), BLOCK=64)
        return out1, out2
