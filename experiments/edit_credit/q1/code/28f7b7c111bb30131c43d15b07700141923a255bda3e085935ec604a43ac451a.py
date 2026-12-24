import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x1_ptr, w1_ptr, out_ptr, ROWS, COLS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    offs = col * BLOCK + tl.arange(0, BLOCK)
    mask = offs < COLS
    a = tl.load(x1_ptr + offs, mask=mask)
    b = tl.load(w1_ptr + row * COLS + offs, mask=mask)
    res = (a != 0) | (b != 0)
    tl.store(out_ptr + row * COLS + offs, res.to(a.dtype), mask=mask)


@triton.jit
def _sub_kernel(x2_ptr, w2_ptr, out_ptr, ROWS, COLS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    offs = col * BLOCK + tl.arange(0, BLOCK)
    mask = offs < COLS
    a = tl.load(x2_ptr + offs, mask=mask)
    b = tl.load(w2_ptr + row * COLS + offs, mask=mask)
    tl.store(out_ptr + row * COLS + offs, a - b, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))

    def forward(self, x1, x2):
        x1 = x1.reshape(-1)
        x2 = x2.reshape(-1)
        rows1 = self.weight_1.shape[0]
        cols1 = self.weight_1.shape[1]
        rows2 = self.weight_2.shape[0]
        cols2 = self.weight_2.shape[1]
        out1 = torch.empty(rows1 * cols1, dtype=x1.dtype, device=x1.device)
        out2 = torch.empty(rows2 * cols2, dtype=x2.dtype, device=x2.device)
        BLOCK = 128
        _logical_or_kernel[(rows1, (cols1 + BLOCK - 1) // BLOCK)](
            x1, self.weight_1, out1, rows1, cols1, BLOCK=BLOCK)
        _sub_kernel[(rows2, (cols2 + BLOCK - 1) // BLOCK)](
            x2, self.weight_2, out2, rows2, cols2, BLOCK=BLOCK)
        return out1, out2
