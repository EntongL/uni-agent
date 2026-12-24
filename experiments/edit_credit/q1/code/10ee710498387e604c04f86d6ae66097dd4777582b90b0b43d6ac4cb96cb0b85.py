import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_sigmoid_kernel(X, Y, M, H, W, BLOCK_SIZE: tl.constexpr):
    # Each program handles a contiguous tile of the flattened (h, w) region for
    # a given output batch index. We map output flat index -> (b, hw) and read
    # from input batch (M-1-b).
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    total = M * H * W
    mask = offs < total

    # offs is a flat index in the output tensor (row-major over (M, H, W)).
    b_out = offs // (H * W)
    hw = offs % (H * W)
    b_in = M - 1 - b_out
    in_flat = b_in * (H * W) + hw

    x = tl.load(X + in_flat, mask=mask)
    y = tl.sigmoid(x)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, H, W = x.shape
        total = M * H * W
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _flip_sigmoid_kernel[grid](x, y, M, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return y
