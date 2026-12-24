import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_exp_kernel(x, out,
                    batch_size, seq_len, half_dim,
                    BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    # map row -> (b, s)
    b = row // seq_len
    s = row % seq_len

    base = x + (b * seq_len + s) * (2 * half_dim)
    block_start = tl.program_id(1) * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < half_dim

    a = tl.load(base + offsets, mask=mask)
    bval = tl.load(base + half_dim + offsets, mask=mask)

    y = tl.sigmoid(a) * bval
    y = tl.exp(y)
    out_base = out + (b * seq_len + s) * half_dim
    tl.store(out_base + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        batch_size, seq_len, hidden_dim = x.shape
        half_dim = hidden_dim // 2
        out = torch.empty((batch_size, seq_len, half_dim), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 32
        grid = (batch_size * seq_len, triton.cdiv(half_dim, BLOCK_SIZE))
        _glu_exp_kernel[grid](x, out, batch_size, seq_len, half_dim, BLOCK_SIZE=BLOCK_SIZE)
        return out
