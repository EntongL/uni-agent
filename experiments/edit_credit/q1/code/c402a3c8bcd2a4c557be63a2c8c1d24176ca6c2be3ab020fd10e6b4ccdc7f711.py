import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_row_kernel(
    X, Y,
    row_stride,
    dim_size,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < dim_size

    ptr = X + row * row_stride + cols
    x = tl.load(ptr, mask=mask, other=float('-inf'))

    x_max = tl.max(x, axis=0)
    x_max = tl.where(x_max == float('-inf'), 0.0, x_max)

    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    s = tl.where(s == 0.0, 1.0, s)

    y = e / s
    y_ptr = Y + row * row_stride + cols
    tl.store(y_ptr, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim=1):
        super(ModelNew, self).__init__()
        self.dim = int(dim)

    def forward(self, x):
        y = torch.empty_like(x)
        dim = self.dim
        if dim < 0:
            dim += x.dim()

        s = x.stride()
        row_stride = s[dim]
        row_count = x.numel() // x.size(dim)
        dim_size = x.size(dim)

        BLOCK = triton.next_power_of_2(dim_size)
        grid = (row_count,)
        _softmax_row_kernel[grid](x, y, row_stride, dim_size, BLOCK=BLOCK)
        return y


def get_inputs():
    input_tensor = torch.randn(64, 128)
    return [input_tensor]


def get_init_inputs():
    return [1]
