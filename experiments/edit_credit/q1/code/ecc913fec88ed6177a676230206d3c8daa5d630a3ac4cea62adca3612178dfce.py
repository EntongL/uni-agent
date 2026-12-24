import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x_ptr, w_ptr, out_ptr, ROWS, COLS, BLOCK: tl.constexpr):
    # out[r, c] = (x[c] != 0) | (w[r, c] != 0)
    pid = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    cmask = c < COLS
    x = tl.load(x_ptr + c, mask=cmask, other=0)
    xnz = x != 0
    for r in range(ROWS):
        w = tl.load(w_ptr + r * COLS + c, mask=cmask, other=0)
        res = xnz | (w != 0)
        tl.store(out_ptr + r * COLS + c, res.to(x.dtype), mask=cmask)


@triton.jit
def _sub_kernel(x_ptr, w_ptr, out_ptr, ROWS, COLS, BLOCK: tl.constexpr):
    # out[r, c] = x[c] - w[r, c]
    pid = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    cmask = c < COLS
    x = tl.load(x_ptr + c, mask=cmask, other=0)
    for r in range(ROWS):
        w = tl.load(w_ptr + r * COLS + c, mask=cmask, other=0)
        tl.store(out_ptr + r * COLS + c, x - w, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))

    def forward(self, x1, x2):
        w1 = self.weight_1
        w2 = self.weight_2
        rows1, cols1 = w1.shape
        rows2, cols2 = w2.shape
        out1 = torch.empty((rows1, cols1), dtype=w1.dtype, device=x1.device)
        out2 = torch.empty((rows2, cols2), dtype=w2.dtype, device=x2.device)
        _logical_or_kernel[(1,)](x1, w1, out1, rows1, cols1, BLOCK=64)
        _sub_kernel[(1,)](x2, w2, out2, rows2, cols2, BLOCK=128)
        return out1, out2
