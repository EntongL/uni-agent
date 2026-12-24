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
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols

    ptr = X + row * n_cols + offs
    x = tl.load(ptr, mask=mask, other=float("-inf"))

    x_max = tl.max(x, axis=0)
    # guard against a fully masked row (shouldn't happen)
    x_max = tl.where(tl.isinf(x_max), 0.0, x_max)

    e = tl.exp(x - x_max)
    e_sum = tl.sum(e, axis=0)
    e_sum = tl.where(e_sum == 0.0, 1.0, e_sum)
    y = e / e_sum

    out_ptr = OUT + row * n_cols + offs
    tl.store(out_ptr, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        dim = self.input_shape
        out = torch.empty_like(x)
        n_cols = x.shape[dim]

        BLOCK_SIZE = triton.next_power_of_2(n_cols)

        if dim == 1:
            rows = x.shape[0]
            grid = (rows,)
            _softmax_kernel[grid](x, out, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        elif dim == 0:
            cols = x.shape[1]
            grid = (cols,)
            _softmax_kernel[grid](x, out, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        else:
            # fallback: treat last dim as the reduction axis for higher-D
            rows = x.numel() // n_cols
            grid = (rows,)
            _softmax_kernel[grid](x, out, n_cols, BLOCK_SIZE=BLOCK_SIZE)

        return out
