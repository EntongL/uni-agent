import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                             height, width,
                             BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one (batch, channel) plane of size height x width
    plane = height * width
    b = pid // 3
    c = pid % 3

    w = tl.load(weight_ptr)
    bias = tl.load(bias_ptr + c)

    # loop over tiles in the plane
    for h0 in range(0, height, BLOCK_H):
        for w0 in range(0, width, BLOCK_W):
            h_idx = h0 + tl.arange(0, BLOCK_H)
            w_idx = w0 + tl.arange(0, BLOCK_W)
            h_mask = h_idx < height
            w_mask = w_idx < width
            mask = h_mask[:, None] & w_mask[None, :]
            base = ((b * 3 + c) * height + h_idx) * width + w_idx
            vals = tl.load(x_ptr + base, mask=mask, other=0.0)
            # PReLU: max(0, x) + weight * min(0, x)
            prelu = tl.maximum(0, vals) + w * tl.minimum(0, vals)
            # tril: keep where row >= col (h_idx >= w_idx)
            tril_mask = h_idx[:, None] >= w_idx[None, :]
            result = tl.where(tril_mask, prelu, 0.0) + bias
            tl.store(out_ptr + base, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        batch, channels, height, width = x.shape
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (batch * channels,)
        _prelu_tril_bias_kernel[grid](
            x, self.prelu.weight, self.bias, out,
            height, width,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
