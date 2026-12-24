import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_reduce_kernel(X, OUT, H, W, BLOCK_W: tl.constexpr):
    # X: [B, C, H, W], OUT: [C, W]
    b = tl.program_id(0)
    c = tl.program_id(1)
    w0 = tl.program_id(2)
    w = w0 * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = w < W
    base = X + (b * C_TOTAL + c) * H * W
    m = tl.full((BLOCK_W,), -float('inf'), dtype=X.dtype.element_ty)
    for h in range(H):
        m = tl.maximum(m, tl.load(base + h * W + w, mask=mask))
    tl.store(OUT + c * W + w, m, mask=mask)


@triton.jit
def _sum_kernel(OUT, RES, W, BLOCK_W: tl.constexpr):
    # OUT: [C, W], RES: [W]
    w0 = tl.program_id(0)
    C = tl.num_programs(1)
    w = w0 * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = w < W
    acc = tl.zeros((BLOCK_W,), dtype=OUT.dtype.element_ty)
    for c in range(C):
        acc += tl.load(OUT + c * W + w, mask=mask)
    tl.store(RES + w, acc, mask=mask)


C_TOTAL = 3
BLOCK_W = 64


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((C, W), device=x.device, dtype=x.dtype)
        grid = (B, C, (W + BLOCK_W - 1) // BLOCK_W)
        _max_reduce_kernel[grid](x, out, H, W, BLOCK_W=BLOCK_W)
        res = torch.empty((W,), device=x.device, dtype=x.dtype)
        _sum_kernel[((W + BLOCK_W - 1) // BLOCK_W, C)](out, res, W, BLOCK_W=BLOCK_W)
        return res
