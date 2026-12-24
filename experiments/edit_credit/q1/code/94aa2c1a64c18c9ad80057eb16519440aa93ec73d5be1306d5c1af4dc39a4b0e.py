import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x1, w1, out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(x1 + offs, mask=mask)
    b = tl.load(w1 + offs, mask=mask)
    result = tl.where(a != 0, 1.0, tl.where(b != 0, 1.0, 0.0))
    tl.store(out + offs, result, mask=mask)


@triton.jit
def _sub_kernel(x2, w2, out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(x2 + offs, mask=mask)
    b = tl.load(w2 + offs, mask=mask)
    tl.store(out + offs, a - b, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))

    def forward(self, x1, x2):
        out1 = torch.empty_like(x1)
        out2 = torch.empty_like(x2)
        n1 = x1.numel()
        n2 = x2.numel()
        _logical_or_kernel[(1,)](x1, self.weight_1, out1, n1, BLOCK=n1)
        _sub_kernel[(1,)](x2, self.weight_2, out2, n2, BLOCK=n2)
        return out1, out2
