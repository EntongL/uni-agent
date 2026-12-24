import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(X, W, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    w = tl.load(W + offs, mask=mask)
    res = tl.where((x != 0) | (w != 0), 1, 0)
    tl.store(OUT + offs, res, mask=mask)


@triton.jit
def _sub_kernel(X, W, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    w = tl.load(W + offs, mask=mask)
    tl.store(OUT + offs, x - w, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))
        self.n1 = in_features_1
        self.n2 = in_features_2

    def forward(self, x1, x2):
        x1 = x1.reshape(-1)
        x2 = x2.reshape(-1)
        out1 = torch.empty(self.n1, device=x1.device, dtype=x1.dtype)
        out2 = torch.empty(self.n2, device=x2.device, dtype=x2.dtype)
        _logical_or_kernel[(1,)](x1, self.weight_1.reshape(-1), out1, self.n1, BLOCK=self.n1)
        _sub_kernel[(1,)](x2, self.weight_2.reshape(-1), out2, self.n2, BLOCK=self.n2)
        return out1, out2
