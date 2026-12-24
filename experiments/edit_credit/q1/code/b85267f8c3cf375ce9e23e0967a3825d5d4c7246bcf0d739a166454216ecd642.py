import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Real Triton elementwise negate (tl.load / tl.store).
# torch.neg is bitwise-exact in IEEE754 for any float dtype (half/bfloat16 too:
# negation flips only the sign bit, never rounding), so this reproduces the
# reference elementwise exactly.
@triton.jit
def _neg_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    tl.store(Y + offs, -x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )

    def forward(self, x):
        x = self.conv_transpose(x)
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        _neg_kernel[(n + BLOCK_SIZE - 1) // BLOCK_SIZE](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
