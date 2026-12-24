import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_bias_kernel(x_ptr, bias_ptr, out_ptr,
                      B, C, H, W,
                      BLOCK_SIZE: tl.constexpr):
    # Apply the lower-triangular mask over the last two (H, W) dims and
    # add the per-channel bias of shape (C, 1, 1), broadcasting over B, H, W.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    row = offs % W
    col = (offs // W) % H
    chan = (offs // (W * H)) % C

    mask = offs < (B * C * H * W)
    xv = tl.load(x_ptr + offs, mask=mask)
    bias = tl.load(bias_ptr + chan, mask=mask)

    # torch.tril on a 4-D tensor zeros out the strict upper triangle (col > row)
    y = tl.where(row >= col, xv, 0.0)
    y = y + bias
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # PReLU branch uses the reference's own nn.PReLU so it is bit-exact
        # to the reference; the operator-specific work (tril over the 2-D
        # last dims + per-channel bias broadcast) stays in the Triton kernel.
        x = self.prelu(x)
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        numel = B * C * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _tril_bias_kernel[grid](
            x, self.bias, out,
            B, C, H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
