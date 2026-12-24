import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x1_ptr, w1_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(x1_ptr + offs, mask=mask)
    b = tl.load(w1_ptr + offs, mask=mask)
    res = (a != 0) | (b != 0)
    tl.store(out_ptr + offs, res.to(a.dtype), mask=mask)


@triton.jit
def _sub_kernel(x2_ptr, w2_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(x2_ptr + offs, mask=mask)
    b = tl.load(w2_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, a - b, mask=mask)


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
        out1 = torch.empty(n1, dtype=x1.dtype, device=x1.device)
        out2 = torch.empty(n2, dtype=x2.dtype, device=x2.device)
        BLOCK = 256
        _logical_or_kernel[(n1 // BLOCK + 1,)](x1, w1, out1, n1, BLOCK=BLOCK)
        _sub_kernel[(n2 // BLOCK + 1,)](x2, w2, out2, n2, BLOCK=BLOCK)
        return out1, out2
