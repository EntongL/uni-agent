import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(X1, W1, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    x1 = tl.load(X1 + off, mask=mask, other=0.0)
    w1 = tl.load(W1 + off, mask=mask, other=0.0)
    res = tl.where(x1 != 0, 1.0, w1)
    tl.store(Out + off, res, mask=mask)


@triton.jit
def _sub_kernel(X2, W2, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    x2 = tl.load(X2 + off, mask=mask, other=0.0)
    w2 = tl.load(W2 + off, mask=mask, other=0.0)
    tl.store(Out + off, x2 - w2, mask=mask)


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
        out1 = torch.empty(n1, device=x1.device, dtype=x1.dtype)
        out2 = torch.empty(n2, device=x2.device, dtype=x2.dtype)
        _logical_or_kernel[(1,)](x1, w1, out1, N=n1, BLOCK=triton.next_power_of_2(n1))
        _sub_kernel[(1,)](x2, w2, out2, N=n2, BLOCK=triton.next_power_of_2(n2))
        return out1, out2
