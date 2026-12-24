import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(X, Out, NROWS, HALF, BLOCK: tl.constexpr):
    # X shape (NROWS, 2*HALF), Out shape (NROWS, HALF).
    # Pure 2D vectorized load; no integer division/modulo in the kernel.
    #   out[r, j] = relu6(X[r, j]) * relu6(X[r, HALF + j])
    start = tl.program_id(0)
    step = tl.num_programs(0)
    offs_r = tl.arange(0, BLOCK)
    offs_j = tl.arange(0, HALF)
    for r0 in range(start, NROWS, step):
        r = r0 + offs_r
        mask_r = r < NROWS
        mask = mask_r[:, None]
        x1 = tl.load(X + r[:, None] * (2 * HALF) + offs_j[None, :], mask=mask)
        x2 = tl.load(X + r[:, None] * (2 * HALF) + HALF + offs_j[None, :], mask=mask)
        r1 = tl.minimum(tl.maximum(x1, 0.0), 6.0)
        r2 = tl.minimum(tl.maximum(x2, 0.0), 6.0)
        tl.store(Out + r[:, None] * HALF + offs_j[None, :], r1 * r2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        C, H, W, D = x.shape
        HALF = D // 2
        NROWS = C * H * W
        out = torch.empty((C, H, W, HALF), dtype=x.dtype, device=x.device)
        grid = (256,)
        _relu6_glu_kernel[grid](x, out, NROWS, HALF, BLOCK=8)
        return out
