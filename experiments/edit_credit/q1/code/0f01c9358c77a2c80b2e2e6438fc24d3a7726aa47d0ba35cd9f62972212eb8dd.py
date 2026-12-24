import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x1, w1, out, N: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(x1 + offs, mask=mask, other=0.0)
    b = tl.load(w1 + offs, mask=mask, other=0.0)
    res = tl.where((a != 0) | (b != 0), 1.0, 0.0)
    tl.store(out + offs, res, mask=mask)


@triton.jit
def _sub_kernel(x2, w2, out, N: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(x2 + offs, mask=mask, other=0.0)
    b = tl.load(w2 + offs, mask=mask, other=0.0)
    tl.store(out + offs, a - b, mask=mask)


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
        out1 = torch.empty(n1, device=x1.device, dtype=torch.float32)
        out2 = torch.empty(n2, device=x2.device, dtype=torch.float32)
        _logical_or_kernel[(1,)](x1, w1, out1, N=n1, BLOCK=max(n1, 1))
        _sub_kernel[(1,)](x2, w2, out2, N=n2, BLOCK=max(n2, 1))
        return out1, out2
