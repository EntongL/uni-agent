import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x_ptr, w_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    w = tl.load(w_ptr + offs, mask=mask)
    res = (x != 0) | (w != 0)
    tl.store(out_ptr + offs, res.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _sub_kernel(x_ptr, w_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    w = tl.load(w_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x - w, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))

    def forward(self, x1, x2):
        out1 = torch.empty((x1.numel(),), dtype=x1.dtype, device=x1.device)
        out2 = torch.empty((x2.numel(),), dtype=x2.dtype, device=x2.device)
        _logical_or_kernel[(1,)](x1, self.weight_1, out1, x1.numel(), BLOCK=128)
        _sub_kernel[(1,)](x2, self.weight_2, out2, x2.numel(), BLOCK=128)
        return out1, out2
