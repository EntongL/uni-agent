import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(x_ptr, t1_ptr, t2_ptr, out_ptr, divisor,
                     channels, x_channels, spatial,
                     BLOCK: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    s = tl.arange(0, BLOCK)
    mask = s < spatial
    # output channel layout:
    #   [0, x_channels)      : x / divisor
    #   [x_channels, 2*x_channels) : tensor1
    #   [2*x_channels, channels)   : tensor2
    if c < x_channels:
        vals = tl.load(x_ptr + (b * x_channels + c) * spatial + s, mask=mask, other=0.0)
        tl.store(out_ptr + (b * channels + c) * spatial + s, vals / divisor, mask=mask)
    elif c < 2 * x_channels:
        tc = c - x_channels
        val = tl.load(t1_ptr + tc)
        tl.store(out_ptr + (b * channels + c) * spatial + s, val, mask=mask)
    else:
        tc = c - 2 * x_channels
        val = tl.load(t2_ptr + tc)
        tl.store(out_ptr + (b * channels + c) * spatial + s, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        batch = x.shape[0]
        x_channels = x.shape[1]
        spatial = x.shape[2] * x.shape[3]
        out = torch.empty((batch, self.channels, x.shape[2], x.shape[3]),
                          device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (batch, self.channels)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out, self.divisor,
            self.channels, x_channels, spatial,
            BLOCK=BLOCK,
        )
        return out
