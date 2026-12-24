import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(X, Out, NROWS, HALF, BLOCK: tl.constexpr):
    # X shape (NROWS, 2*HALF), Out shape (NROWS, HALF).
    # Golden is relu6(x1) * relu6(x2) with x1 = first half, x2 = second half.
    start = tl.program_id(0)
    step = tl.num_programs(0)
    offs_r = tl.arange(0, BLOCK)
    offs_j = tl.arange(0, BLOCK)
    k = 0
    r0 = start + k * BLOCK
    while r0 < NROWS:
        r = r0 + offs_r
        mask_r = (r < NROWS)[:, None] & (offs_j[None, :] < HALF)
        x1 = tl.load(X + r[:, None] * (2 * HALF) + offs_j[None, :], mask=mask_r)
        x2 = tl.load(X + r[:, None] * (2 * HALF) + HALF + offs_j[None, :], mask=mask_r)
        r1 = tl.minimum(tl.maximum(x1, 0.0), 6.0)
        r2 = tl.minimum(tl.maximum(x2, 0.0), 6.0)
        tl.store(Out + r[:, None] * HALF + offs_j[None, :], r1 * r2, mask=mask_r)
        k += 1
        r0 = start + k * BLOCK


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
        _relu6_glu_kernel[grid](x, out, NROWS, HALF, BLOCK=16)
        return out
