import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def softmax_exp_kernel(X, OUT, width, height, BLOCK_W: tl.constexpr):
    # Each program handles one row (dim=1) for a given batch and width index
    # X is (batch, height, width), we softmax over dim=1 (height)
    b = tl.program_id(0)
    w = tl.program_id(1)
    # Load the entire column: X[b, :, w]
    h = tl.arange(0, BLOCK_H)
    mask = h < height
    x = tl.load(X + (b * height + h) * width + w, mask=mask, other=float('-inf'))
    # softmax along height (dim=1)
    x_max = tl.max(x, axis=0)
    x_shifted = x - x_max
    x_exp = tl.exp(x_shifted)
    x_sum = tl.sum(x_exp, axis=0)
    softmax_result = x_exp / x_sum
    # then exp of softmax
    result = tl.exp(softmax_result)
    tl.store(OUT + (b * height + h) * width + w, result, mask=mask)


@triton.jit
def softmax_exp_2d_kernel(X, OUT, height, width, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # Each program handles a tile of (BLOCK_H, BLOCK_W) in the height-width plane for one batch
    b = tl.program_id(0)
    # Load the full row block for this batch: we need the entire dim=1 axis for softmax
    # Load X[b, 0:height, 0:width]
    h = tl.arange(0, BLOCK_H)
    w = tl.arange(0, BLOCK_W)
    mask_h = h < height
    mask_w = w < width
    mask_2d = mask_h[:, None] & mask_w[None, :]
    ptr = X + (b * height + h[:, None]) * width + w[None, :]
    x = tl.load(ptr, mask=mask_2d, other=float('-inf'))
    # softmax along dim=1 (height axis, axis=0 in our tile)
    x_max = tl.max(x, axis=0)
    x_shifted = x - x_max
    x_exp = tl.exp(x_shifted)
    x_sum = tl.sum(x_exp, axis=0)
    softmax_result = x_exp / x_sum
    result = tl.exp(softmax_result)
    out_ptr = OUT + (b * height + h[:, None]) * width + w[None, :]
    tl.store(out_ptr, result, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        batch, height, width = x.shape
        # Use 2D tiling: one program per batch element, each handles the full height x width
        grid = (batch,)
        softmax_exp_2d_kernel[grid](x, out, height, width, BLOCK_H=height, BLOCK_W=width)
        return out
