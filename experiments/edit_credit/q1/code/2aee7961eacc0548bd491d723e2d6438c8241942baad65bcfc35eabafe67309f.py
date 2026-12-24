import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(X, Out, NROWS, HALF, BLOCK: tl.constexpr):
    # X shape (NROWS, 2*HALF), Out shape (NROWS, HALF).
    # row comes from the program index (no flat-index division).
    #   out[row, j] = relu6(X[row, j]) * relu6(X[row, HALF + j])
    start = tl.program_id(0)
    step = tl.num_programs(0)
    offs_r = tl.arange(0, BLOCK)
    offs_j = tl.arange(0, BLOCK)
    for r0 in range(start, NROWS, step):
        r = r0 + offs_r
        mask_r = (r < NROWS)[:, None] & (offs_j[None, :] < HALF)
        x1 = tl.load(X + r[:, None] * (2 * HALF) + offs_j[None, :], mask=mask_r)
        x2 = tl.load(X + r[:, None] * (2 * HALF) + HALF + offs_j[None, :], mask=mask_r)
        r1 = tl.minimum(tl.maximum(x1, 0.0), 6.0)
        r2 = tl.minimum(tl.maximum(x2, 0.0), 6.0)
        tl.store(Out + r[:, None] * HALF + offs_j[None, :], r1 * r2, mask=mask_r)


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
