import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x_ptr, w_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    w = tl.load(w_ptr + offs, mask=mask)
    res = (x != 0) | (w != 0)
    tl.store(out_ptr + offs, res.to(x.dtype), mask=mask)


@triton.jit
def _sub_kernel(x_ptr, w_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    w = tl.load(w_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x - w, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))

    def forward(self, x1, x2):
        w1 = self.weight_1.reshape(-1)
        w2 = self.weight_2.reshape(-1)
        n1 = x1.numel()
        n2 = x2.numel()
        out1 = torch.empty(x1.shape, dtype=w1.dtype, device=x1.device)
        out2 = torch.empty(x2.shape, dtype=w2.dtype, device=x2.device)
        _logical_or_kernel[(1,)](x1, w1, out1, n1, BLOCK=64)
        _sub_kernel[(1,)](x2, w2, out2, n2, BLOCK=128)
        return out1, out2
