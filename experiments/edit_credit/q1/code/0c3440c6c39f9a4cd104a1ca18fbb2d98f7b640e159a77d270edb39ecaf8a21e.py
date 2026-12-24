import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x_ptr, w_ptr, out_ptr, rows, cols, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    col = pid * BLOCK + tl.arange(0, BLOCK)
    cmask = col < cols
    for r in range(rows):
        x = tl.load(x_ptr + col, mask=cmask, other=0)
        w = tl.load(w_ptr + r * cols + col, mask=cmask, other=0)
        res = (x != 0) | (w != 0)
        tl.store(out_ptr + r * cols + col, res.to(out_ptr.dtype.element_ty), mask=cmask)


@triton.jit
def _sub_kernel(x_ptr, w_ptr, out_ptr, rows, cols, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    col = pid * BLOCK + tl.arange(0, BLOCK)
    cmask = col < cols
    for r in range(rows):
        x = tl.load(x_ptr + col, mask=cmask, other=0)
        w = tl.load(w_ptr + r * cols + col, mask=cmask, other=0)
        tl.store(out_ptr + r * cols + col, x - w, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))

    def forward(self, x1, x2):
        rows1, cols1 = self.weight_1.shape
        rows2, cols2 = self.weight_2.shape
        out1 = torch.empty((rows1, cols1), dtype=x1.dtype, device=x1.device)
        out2 = torch.empty((rows2, cols2), dtype=x2.dtype, device=x2.device)
        _logical_or_kernel[(1,)](x1, self.weight_1, out1, rows1, cols1, BLOCK=128)
        _sub_kernel[(1,)](x2, self.weight_2, out2, rows2, cols2, BLOCK=128)
        return out1, out2
