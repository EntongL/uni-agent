import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x1_ptr, w1_ptr, out_ptr, N1, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N1
    a = tl.load(x1_ptr + offs, mask=mask, other=0.0)
    b = tl.load(w1_ptr + offs, mask=mask, other=0.0)
    res = tl.where((a != 0) | (b != 0), 1.0, 0.0)
    tl.store(out_ptr + offs, res, mask=mask)


@triton.jit
def _sub_kernel(x2_ptr, w2_ptr, out_ptr, N2, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N2
    a = tl.load(x2_ptr + offs, mask=mask, other=0.0)
    b = tl.load(w2_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, a - b, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.in_features_1 = in_features_1
        self.in_features_2 = in_features_2
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))

    def forward(self, x1, x2):
        n1 = self.in_features_1
        n2 = self.in_features_2
        out = torch.empty(n1 + n2, dtype=x1.dtype, device=x1.device)
        _logical_or_kernel[(1,)](x1, self.weight_1, out, n1, BLOCK=32)
        _sub_kernel[(1,)](x2, self.weight_2, out + n1, n2, BLOCK=64)
        return out
