import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                             num_channels, height, width,
                             BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    batch = pid // num_channels
    channel = pid % num_channels

    # PReLU weight: single parameter shared across channels
    w = tl.load(weight_ptr)

    h_start = 0
    while h_start < height:
        h_offsets = h_start + tl.arange(0, BLOCK_H)
        w_offsets = tl.arange(0, BLOCK_W)
        h_mask = h_offsets < height
        w_mask = w_offsets < width
        mask = h_mask[:, None] & w_mask[None, :]

        ptr = x_ptr + (batch * num_channels + channel) * height * width \
              + h_offsets[:, None] * width + w_offsets[None, :]
        x = tl.load(ptr, mask=mask, other=0.0)

        # PReLU
        y = tl.where(x > 0, x, x * w)

        # tril: zero out upper triangle (row < col)
        y = tl.where(h_offsets[:, None] >= w_offsets[None, :], y, 0.0)

        # add bias (per channel)
        b = tl.load(bias_ptr + channel)
        y = y + b

        out_ptr = out_ptr + (batch * num_channels + channel) * height * width \
            + h_offsets[:, None] * width + w_offsets[None, :]
        tl.store(out_ptr, y, mask=mask)

        h_start += BLOCK_H


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch, channels, height, width = x.shape
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (batch * channels,)
        _prelu_tril_bias_kernel[grid](
            x, self.prelu.weight, self.bias, out,
            channels, height, width,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
