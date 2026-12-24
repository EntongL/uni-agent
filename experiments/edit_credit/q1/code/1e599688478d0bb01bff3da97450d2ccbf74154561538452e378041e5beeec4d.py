import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_exp_kernel(x_ptr, out_ptr,
                    half_dim,
                    BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    # row indexes over batch_size * seq_len
    # each row has hidden_dim = 2 * half_dim elements
    # output row has half_dim elements
    row_start = row * (2 * half_dim)
    block_start = tl.program_id(1) * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < half_dim
    a = tl.load(x_ptr + row_start + offs, mask=mask)
    b = tl.load(x_ptr + row_start + half_dim + offs, mask=mask)
    y = a * tl.sigmoid(b)
    y = tl.exp(y)
    out_row_start = row * half_dim
    tl.store(out_ptr + out_row_start + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        batch_size, seq_len, hidden_dim = x.shape
        half_dim = hidden_dim // 2
        out = torch.empty((batch_size, seq_len, half_dim), device=x.device, dtype=x.dtype)
        rows = batch_size * seq_len
        BLOCK_SIZE = 32
        grid = (rows, triton.cdiv(half_dim, BLOCK_SIZE))
        _glu_exp_kernel[grid](x, out, half_dim, BLOCK_SIZE=BLOCK_SIZE)
        return out
