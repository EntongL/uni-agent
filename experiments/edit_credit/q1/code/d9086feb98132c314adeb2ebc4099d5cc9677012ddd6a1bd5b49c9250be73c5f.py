import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(X, W, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    w = tl.load(W + offs, mask=mask)
    r = tl.math.logical_or(x != 0, w != 0)
    tl.store(Out + offs, r.to(x.dtype), mask=mask)


@triton.jit
def _sub_kernel(X, W, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    w = tl.load(W + offs, mask=mask)
    tl.store(Out + offs, x - w, mask=mask)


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
        n1 = x1.numel()
        n2 = x2.numel()
        out1 = torch.empty_like(x1)
        out2 = torch.empty_like(x2)
        _logical_or_kernel[(1,)](x1, w1, out1, n1, BLOCK=n1)
        _sub_kernel[(1,)](x2, w2, out2, n2, BLOCK=n2)
        return out1.reshape(-1, w1.numel() // n1), out2.reshape(-1, w2.numel() // n2)
