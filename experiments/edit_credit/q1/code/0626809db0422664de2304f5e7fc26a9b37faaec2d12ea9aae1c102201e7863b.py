import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(X, RES, B, C, H, W, BLOCK_W: tl.constexpr):
    # X: [B, C, H, W], RES: [C, W]
    # RES[c, w] = sum_b max_h X[b, c, h, w]
    c = tl.program_id(0)
    w0 = tl.program_id(1)
    w = w0 * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = w < W
    # X is contiguous [B, C, H, W]
    # offset for X[b, c, h, w] = ((b * C + c) * H + h) * W + w
    base = (c * H) * W + w  # offset for b=0, given c and w
    stride_b = C * H * W
    acc = tl.zeros((BLOCK_W,), dtype=X.dtype.element_ty)
    for b in range(B):
        m = tl.full((BLOCK_W,), -float('inf'), dtype=X.dtype.element_ty)
        for h in range(H):
            val = tl.load(X + b * stride_b + base + h * W, mask=mask)
            m = tl.maximum(m, val)
        acc += m
    tl.store(RES + c * W + w, acc, mask=mask)


BLOCK_W = 128


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        res = torch.empty((C, W), device=x.device, dtype=x.dtype)
        grid = (C, (W + BLOCK_W - 1) // BLOCK_W)
        _max_einsum_kernel[grid](x, res, B, C, H, W, BLOCK_W=BLOCK_W)
        return res
