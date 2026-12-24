import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(
    X,
    Y,
    stride_row,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(X + row * stride_row + offs, mask=mask, other=float("-inf"))
    x_max = tl.max(x, 0)
    # guard against all -inf rows
    x_max = tl.where(x_max == float("-inf"), 0.0, x_max)
    e = tl.exp(x - x_max)
    denom = tl.sum(e, 0)
    y = e / denom
    tl.store(Y + row * stride_row + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        dim = self.input_shape
        if dim < 0:
            dim += x.dim()
        x = x.contiguous()
        out = torch.empty_like(x)
        # rows are everything except the reduction dim; reduction dim is innermost
        rows = 1
        for i in range(x.dim()):
            if i != dim:
                rows *= x.shape[i]
        N = x.shape[dim]
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_kernel[(rows,)](
            x,
            out,
            N,
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
