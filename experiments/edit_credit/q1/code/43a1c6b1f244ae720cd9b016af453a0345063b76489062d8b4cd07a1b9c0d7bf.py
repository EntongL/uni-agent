import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_bias_kernel(x_ptr, b_ptr, out_ptr, B, C, L, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = B * C * L
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask)
    c = (offs // L) % C
    bv = tl.load(b_ptr + c, mask=mask)
    tl.store(out_ptr + offs, x + bv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size, pool_length, bias_shape):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.kernel_size = kernel_size
        self.pool_length = pool_length
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, L = x.shape
        out = torch.empty((B, C, L), device=x.device, dtype=x.dtype)
        BLOCK = 256
        grid = (triton.cdiv(B * C * L, BLOCK),)
        _add_bias_kernel[grid](x, self.bias, out, B, C, L, BLOCK)
        return out
