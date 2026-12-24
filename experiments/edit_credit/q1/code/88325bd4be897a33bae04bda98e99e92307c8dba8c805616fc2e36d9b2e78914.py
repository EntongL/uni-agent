import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_dim_kernel(
    X, Y,
    dim,
    dim_size,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < dim_size

    ptr = X + row * dim_size + cols
    x = tl.load(ptr, mask=mask, other=float('-inf'))

    x_max = tl.max(x, axis=0)
    # Avoid exp overflow when the whole row is -inf
    x_max = tl.where(x_max == float('-inf'), 0.0, x_max)

    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    s = tl.where(s == 0.0, 1.0, s)

    y = e / s
    y_ptr = Y + row * dim_size + cols
    tl.store(y_ptr, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim=1):
        super(ModelNew, self).__init__()
        self.dim = int(dim)

    def forward(self, x):
        y = torch.empty_like(x)
        if self.dim < 0:
            self.dim += x.dim()
        dim = self.dim

        dim_size = x.shape[dim]
        outer = 1
        for i in range(dim):
            outer *= x.shape[i]
        inner = 1
        for i in range(dim + 1, x.dim()):
            inner *= x.shape[i]

        x2 = x.reshape(outer, dim_size, inner)
        y2 = y.reshape(outer, dim_size, inner)

        BLOCK = triton.next_power_of_2(dim_size)
        grid = (outer * inner,)
        _softmax_dim_kernel[grid](x2, y2, dim, dim_size, BLOCK=BLOCK)
        return y


def get_inputs():
    input_tensor = torch.randn(64, 128)
    return [input_tensor]


def get_init_inputs():
    return [1]
