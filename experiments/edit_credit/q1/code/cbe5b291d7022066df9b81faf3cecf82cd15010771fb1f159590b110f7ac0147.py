import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(X, RES, C, H, W, BLOCK_W: tl.constexpr):
    # X: [B, C, H, W], RES: [C, W]
    # einsum "ijk->kj" on x[b,c,h,w] after max over h:
    # RES[c, w] = sum over b of max over h of X[b, c, h, w]
    # grid: (C, W_tiles)
    c = tl.program_id(0)
    w0 = tl.program_id(1)
    w = w0 * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = w < W
    # RES[c, w] = sum_b max_h X[b, c, h, w]
    # For each b, compute max over h, then accumulate
    acc = tl.zeros((BLOCK_W,), dtype=X.dtype.element_ty)
    for b in range(B):
        m = tl.full((BLOCK_W,), -float('inf'), dtype=X.dtype.element_ty)
        for h in range(H):
            m = tl.maximum(m, tl.load(X + ((b * C + c) * H + h) * W + w, mask=mask))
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
        _max_einsum_kernel[grid](x, res, C, H, W, B=B, BLOCK_W=BLOCK_W)
        return res
