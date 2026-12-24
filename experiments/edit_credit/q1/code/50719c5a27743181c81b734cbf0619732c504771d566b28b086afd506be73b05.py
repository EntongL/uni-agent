import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_triu_bias_kernel(x_ptr, bias_ptr, out_ptr,
                           batch_size, input_size,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col_block_start = tl.program_id(1) * BLOCK_SIZE
    col_offsets = col_block_start + tl.arange(0, BLOCK_SIZE)
    col_mask = col_offsets < input_size

    x_ptrs = x_ptr + row * input_size + col_offsets
    x = tl.load(x_ptrs, mask=col_mask)
    # GELU (exact erf form)
    gelu_x = x * 0.5 * (1 + tl.math.erf(x * 0.7071067811865476))
    # triu diagonal=1: keep where col >= row + 1
    triu_mask = col_offsets >= (row + 1)
    gelu_x = tl.where(triu_mask & col_mask, gelu_x, 0.0)
    bias = tl.load(bias_ptr + col_offsets, mask=col_mask)
    out = gelu_x + bias
    tl.store(out_ptr + row * input_size + col_offsets, out, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_size):
        super().__init__()
        self.input_size = input_size
        self.bias = nn.Parameter(torch.randn(bias_size))

    def forward(self, x):
        batch_size, input_size = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (batch_size, triton.cdiv(input_size, BLOCK_SIZE))
        _gelu_triu_bias_kernel[grid](x, self.bias, out, batch_size, input_size,
                                     BLOCK_SIZE=BLOCK_SIZE)
        return out
