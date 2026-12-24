import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x1_ptr, w1_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(x1_ptr + offs, mask=mask)
    b = tl.load(w1_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, (a != 0) | (b != 0), mask=mask)


@triton.jit
def _sub_kernel(x2_ptr, w2_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(x2_ptr + offs, mask=mask)
    b = tl.load(w2_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, a - b, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))
        self.n1 = in_features_1
        self.n2 = in_features_2

    def forward(self, x1, x2):
        out1 = torch.empty((self.n1,), device=x1.device, dtype=torch.bool)
        out2 = torch.empty((self.n2,), device=x2.device, dtype=x2.dtype)
        _logical_or_kernel[(1,)](x1, self.weight_1, out1, self.n1, BLOCK=self.n1)
        _sub_kernel[(1,)](x2, self.weight_2, out2, self.n2, BLOCK=self.n2)
        return out1, out2
