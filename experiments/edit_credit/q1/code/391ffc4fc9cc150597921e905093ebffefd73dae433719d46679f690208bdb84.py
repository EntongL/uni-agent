import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(
    X,
    OUT,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    # One program per row; softmax is applied along the contiguous row axis.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols

    ptr = X + row * n_cols + offs
    x = tl.load(ptr, mask=mask, other=float("-inf"))

    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e_sum = tl.sum(e, axis=0)
    y = e / e_sum

    out_ptr = OUT + row * n_cols + offs
    tl.store(out_ptr, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        # Reference applies softmax along the last axis (dim == 1 for the 2D
        # (64, 128) input), which is the contiguous axis.
        x = x.contiguous()
        n_cols = x.shape[-1]
        out = torch.empty_like(x)

        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        rows = x.numel() // n_cols
        grid = (rows,)
        _softmax_kernel[grid](x, out, n_cols, BLOCK_SIZE=BLOCK_SIZE)

        return out
