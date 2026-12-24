import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(x_ptr, bias_ptr, weight,
                             height, width, num_w_blocks,
                             BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    batch = tl.program_id(0)
    channel = tl.program_id(1)
    block_id = tl.program_id(2)

    h_block = block_id // num_w_blocks
    w_block = block_id % num_w_blocks

    h_start = h_block * BLOCK_H
    w_start = w_block * BLOCK_W

    h_off = h_start + tl.arange(0, BLOCK_H)
    w_off = w_start + tl.arange(0, BLOCK_W)

    h_mask = h_off < height
    w_mask = w_off < width
    mask = h_mask[:, None] & w_mask[None, :]

    ptr = x_ptr + ((batch * 3 + channel) * height + h_off[:, None]) * width + w_off[None, :]
    x = tl.load(ptr, mask=mask, other=0.0)

    # PReLU: weight * x if x < 0 else x
    result = tl.where(x < 0, weight * x, x)

    # tril: zero out upper triangle (row < col)
    result = tl.where(h_off[:, None] >= w_off[None, :], result, 0.0)

    # add bias (per-channel)
    bias_val = tl.load(bias_ptr + channel)
    result = result + bias_val

    tl.store(ptr, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        height, width = x.shape[2], x.shape[3]
        batch, channels = x.shape[0], x.shape[1]

        BLOCK_H = 32
        BLOCK_W = 32
        num_h_blocks = (height + BLOCK_H - 1) // BLOCK_H
        num_w_blocks = (width + BLOCK_W - 1) // BLOCK_W
        grid = (batch, channels, num_h_blocks * num_w_blocks)

        _prelu_tril_bias_kernel[grid](
            x, self.bias,
            self.prelu.weight.item(),
            height, width, num_w_blocks,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return x
