import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x1, w1, out, IN_F, OUT_F, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < IN_F
    x = tl.load(x1 + offs, mask=mask)
    for r in range(0, OUT_F):
        w = tl.load(w1 + r * IN_F + offs, mask=mask)
        res = tl.where(x != 0, 1.0, tl.where(w != 0, 1.0, 0.0))
        tl.store(out + r * IN_F + offs, res, mask=mask)


@triton.jit
def _sub_kernel(x2, w2, out, IN_F, OUT_F, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < IN_F
    x = tl.load(x2 + offs, mask=mask)
    for r in range(0, OUT_F):
        w = tl.load(w2 + r * IN_F + offs, mask=mask)
        tl.store(out + r * IN_F + offs, (x - w) * 0.5, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.in_features_1 = in_features_1
        self.in_features_2 = in_features_2
        self.out_features = out_features
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))

    def forward(self, x1, x2):
        out1 = torch.empty(self.out_features * self.in_features_1, dtype=x1.dtype, device=x1.device)
        out2 = torch.empty(self.out_features * self.in_features_2, dtype=x2.dtype, device=x2.device)
        _logical_or_kernel[(1,)](x1, self.weight_1, out1, self.in_features_1, self.out_features, BLOCK=self.in_features_1)
        _sub_kernel[(1,)](x2, self.weight_2, out2, self.in_features_2, self.out_features, BLOCK=self.in_features_2)
        return out1, out2
