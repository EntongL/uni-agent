import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x1_ptr, w1_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x1_ptr + offs, mask=mask)
    w = tl.load(w1_ptr + offs, mask=mask)
    res = tl.where((x != 0) | (w != 0), 1.0, 0.0)
    tl.store(out_ptr + offs, res, mask=mask)


@triton.jit
def _sub_kernel(x2_ptr, w2_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x2_ptr + offs, mask=mask)
    w = tl.load(w2_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x - w, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))

    def forward(self, x1, x2):
        out1 = torch.empty_like(self.weight_1)
        out2 = torch.empty_like(self.weight_2)
        n1 = self.weight_1.numel()
        n2 = self.weight_2.numel()
        _logical_or_kernel[(1,)](x1, self.weight_1, out1, n1, BLOCK=32)
        _sub_kernel[(1,)](x2, self.weight_2, out2, n2, BLOCK=64)
        return out1, out2
