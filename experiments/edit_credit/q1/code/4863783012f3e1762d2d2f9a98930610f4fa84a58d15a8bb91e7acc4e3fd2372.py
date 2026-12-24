import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x1, w1, out, IN_F, OUT_F, BLOCK: tl.constexpr):
    # out[o] = (x1[o % IN_F] != 0) or (w1[o // IN_F, o % IN_F] != 0)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < OUT_F * IN_F
    c = offs % IN_F
    x = tl.load(x1 + c, mask=mask)
    w = tl.load(w1 + offs, mask=mask)
    res = tl.where(x != 0, 1.0, tl.where(w != 0, 1.0, 0.0))
    tl.store(out + offs, res, mask=mask)


@triton.jit
def _sub_kernel(x2, w2, out, OUT_F, BLOCK: tl.constexpr):
    # out[o] = x2[0] - w2[o]   (scalar x2[0] broadcast against weight_2)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < OUT_F
    x = tl.load(x2)
    w = tl.load(w2 + offs, mask=mask)
    tl.store(out + offs, x - w, mask=mask)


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
        _logical_or_kernel[(1,)](x1, self.weight_1, out1, self.in_features_1, self.out_features,
                                 BLOCK=self.out_features * self.in_features_1)
        _sub_kernel[(1,)](x2, self.weight_2, out2, self.out_features * self.in_features_2,
                          BLOCK=self.out_features * self.in_features_2)
        return out1, out2
