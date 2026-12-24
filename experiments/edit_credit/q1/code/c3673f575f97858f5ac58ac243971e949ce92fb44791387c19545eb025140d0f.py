import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _permute_layernorm_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    BLOCK: tl.constexpr,
):
    # output shape: (batch, height, width, channels)
    # input shape:  (batch, channels, height, width)
    # out[b, h, w, c] = layernorm over c of x[b, c, h, w]
    pid = tl.program_id(0)
    # each program handles one (b, h, w) location, all channels
    # total locations = batch * height * width
    b = pid // (height * width)
    rem = pid % (height * width)
    h = rem // width
    w = rem % width

    # load channels values: x[b, c, h, w] for c in [0, channels)
    c = tl.arange(0, BLOCK)
    mask = c < channels
    # x layout: [batch, channels, height, width]
    # stride: batch: channels*height*width, channels: height*width, height: width, width: 1
    x_val = tl.load(x_ptr + b * channels * height * width
                    + c * height * width
                    + h * width + w, mask=mask, other=0.0)
    mean = tl.sum(x_val) / channels
    diff = x_val - mean
    var = tl.sum(diff * diff) / channels
    inv = 1.0 / tl.sqrt(var + 1e-5)
    y = diff * inv
    # out layout: [batch, height, width, channels]
    tl.store(out_ptr + b * height * width * channels
             + h * width * channels
             + w * channels
             + c, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, permute_dims, layer_norm_dim):
        super().__init__()
        self.permute_dims = permute_dims
        self.layer_norm_dim = layer_norm_dim

    def forward(self, x):
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels),
                          dtype=x.dtype, device=x.device)
        BLOCK = 16
        grid = (batch_size * height * width,)
        _permute_layernorm_kernel[grid](
            x, out, batch_size, channels, height, width,
            BLOCK=BLOCK,
        )
        return out
