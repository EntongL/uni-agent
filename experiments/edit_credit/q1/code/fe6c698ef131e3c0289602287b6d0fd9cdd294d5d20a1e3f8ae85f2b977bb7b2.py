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
    # Each program handles one contiguous row of X; softmax is applied along
    # that row (the last axis of the (rows, n_cols) view).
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
        x = x.contiguous()
        dim = self.input_shape
        n_cols = x.shape[dim]
        BLOCK_SIZE = triton.next_power_of_2(n_cols)

        if dim == 0:
            # Reduce along the leading axis: view the transposed tensor so the
            # reduction axis becomes the last (contiguous) axis, run the kernel,
            # then transpose back to the original layout.
            xt = x.t().contiguous()
            yt = torch.empty_like(xt)
            rows = xt.shape[0]
            grid = (rows,)
            _softmax_kernel[grid](xt, yt, n_cols, BLOCK_SIZE=BLOCK_SIZE)
            out = yt.t().contiguous()
        else:
            # Reduce along the last axis (dim == 1, the reference case).
            out = torch.empty_like(x)
            rows = x.shape[0]
            grid = (rows,)
            _softmax_kernel[grid](x, out, n_cols, BLOCK_SIZE=BLOCK_SIZE)

        return out
