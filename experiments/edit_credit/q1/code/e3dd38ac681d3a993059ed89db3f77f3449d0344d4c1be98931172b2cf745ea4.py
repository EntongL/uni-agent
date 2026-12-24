import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(
    x_ptr, out_ptr,
    height, width,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # Each program handles one (batch, width-tile) column block.
    # Softmax along dim=1 (height), then exp.
    b = tl.program_id(0)
    w0 = tl.program_id(1) * BLOCK_W

    h_off = tl.arange(0, BLOCK_H)
    w_off = w0 + tl.arange(0, BLOCK_W)
    mask_w = w_off < width

    # Load tile: [BLOCK_H, BLOCK_W]
    ptrs = x_ptr + (b * height + h_off)[:, None] * width + w_off[None, :]
    tile = tl.load(ptrs, mask=mask_w[None, :], other=float('-inf'))

    # Softmax along height (axis 0)
    x_max = tl.max(tile, axis=0)
    exp_tile = tl.exp(tile - x_max)
    denom = tl.sum(exp_tile, axis=0)
    softmax_tile = exp_tile / denom
    result = tl.exp(softmax_tile)

    out_ptrs = out_ptr + (b * height + h_off)[:, None] * width + w_off[None, :]
    tl.store(out_ptrs, result, mask=mask_w[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch, height, width = x.shape
        BLOCK_W = 32
        grid = (batch, triton.cdiv(width, BLOCK_W))
        _softmax_exp_kernel[grid](x, out, height, width, BLOCK_H=height, BLOCK_W=BLOCK_W)
        return out
