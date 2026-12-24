import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_copy_kernel(X1, X2, OUT, N, HW, C1, C2, BLOCK: tl.constexpr):
    # X1: [N, C1, HW], X2: [N, C2, HW], OUT: [N, C1+C2, HW]
    n = tl.program_id(0)
    c = tl.program_id(1)
    hw_block = tl.program_id(2)
    if c < C1:
        src = X1 + (n * C1 + c) * HW
    else:
        src = X2 + (n * C2 + (c - C1)) * HW
    dst = OUT + (n * (C1 + C2) + c) * HW
    start = hw_block * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < HW
    x = tl.load(src + offs, mask=mask, other=0.0)
    tl.store(dst + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        N = x1.shape[0]
        C1 = x1.shape[1]
        C2 = x2.shape[1]
        HW = x1.shape[2] * x1.shape[3]
        out = torch.empty((N, C1 + C2, HW), device=x1.device, dtype=x1.dtype)
        BLOCK = 1024
        hw_blocks = (HW + BLOCK - 1) // BLOCK
        grid = (N, C1 + C2, hw_blocks)
        _cat_copy_kernel[grid](x1, x2, out, N, HW, C1, C2, BLOCK=BLOCK)
        return out
