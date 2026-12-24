import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, num_rows, dim_size,
                          BLOCK_DIM: tl.constexpr):
    row = tl.program_id(0)
    if row < num_rows:
        base = row * dim_size
        cols = tl.arange(0, BLOCK_DIM)
        mask = cols < dim_size
        vals = tl.load(x_ptr + base + cols, mask=mask, other=0.0)
        # tanh
        t = tl.math.tanh(vals)
        # softmax over dim
        t_max = tl.max(t, axis=0)
        exp = tl.exp(t - t_max)
        exp = tl.where(mask, exp, 0.0)
        total = tl.sum(exp, axis=0)
        result = exp / total
        tl.store(out_ptr + base + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # softmax over dim=1
        dim_size = shape[1]
        num_rows = x.numel() // dim_size
        out = torch.empty_like(x)
        # next power of 2 for dim_size
        BLOCK_DIM = 1
        while BLOCK_DIM < dim_size:
            BLOCK_DIM *= 2
        _tanh_softmax_kernel[(num_rows,)](
            x, out, num_rows, dim_size,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
