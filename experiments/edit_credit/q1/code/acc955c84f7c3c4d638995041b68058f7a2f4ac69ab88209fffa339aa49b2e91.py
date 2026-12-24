import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x1_ptr, w1_ptr, out_ptr, ROWS, COLS, BLOCK: tl.constexpr):
    for r in range(tl.program_id(0), ROWS, tl.num_programs(0)):
        cols = tl.arange(0, BLOCK)
        xv = tl.load(x1_ptr + cols)
        wv = tl.load(w1_ptr + r * COLS + cols)
        tl.store(out_ptr + r * COLS + cols, (xv != 0) | (wv != 0))


@triton.jit
def _sub_kernel(x2_ptr, w2_ptr, out_ptr, ROWS, COLS, BLOCK: tl.constexpr):
    for r in range(tl.program_id(0), ROWS, tl.num_programs(0)):
        cols = tl.arange(0, BLOCK)
        xv = tl.load(x2_ptr + cols)
        wv = tl.load(w2_ptr + r * COLS + cols)
        tl.store(out_ptr + r * COLS + cols, xv - wv)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))
        self.rows = out_features
        self.c1 = in_features_1
        self.c2 = in_features_2

    def forward(self, x1, x2):
        out1 = torch.empty((self.rows, self.c1), device=x1.device, dtype=torch.bool)
        out2 = torch.empty((self.rows, self.c2), device=x2.device, dtype=x2.dtype)
        _logical_or_kernel[(256,)](x1, self.weight_1, out1, self.rows, self.c1, BLOCK=self.c1)
        _sub_kernel[(256,)](x2, self.weight_2, out2, self.rows, self.c2, BLOCK=self.c2)
        return out1, out2
