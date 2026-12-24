import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x1_ptr, w1_ptr, out1_ptr, x2_ptr, w2_ptr, out2_ptr,
                  ROWS1, COLS1, ROWS2, COLS2, BLOCK1: tl.constexpr, BLOCK2: tl.constexpr):
    c1 = tl.arange(0, BLOCK1)
    m1 = c1 < COLS1
    x1 = tl.load(x1_ptr + c1, mask=m1, other=0)
    x1nz = x1 != 0
    for r in range(ROWS1):
        w = tl.load(w1_ptr + r * COLS1 + c1, mask=m1, other=0)
        tl.store(out1_ptr + r * COLS1 + c1, (x1nz | (w != 0)).to(x1.dtype), mask=m1)
    c2 = tl.arange(0, BLOCK2)
    m2 = c2 < COLS2
    x2 = tl.load(x2_ptr + c2, mask=m2, other=0)
    for r in range(ROWS2):
        w = tl.load(w2_ptr + r * COLS2 + c2, mask=m2, other=0)
        tl.store(out2_ptr + r * COLS2 + c2, x2 - w, mask=m2)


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
        _fused_kernel[(1,)](x1, w1, out1, x2, w2, out2, rows1, cols1, rows2, cols2,
                            BLOCK1=64, BLOCK2=128)
        return out1, out2
