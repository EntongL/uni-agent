import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _polar_logor_kernel(X, Y, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)

    # polar_x = x * (cos(y) + i sin(y))
    #   real = x * cos(y), imag = x * sin(y)
    cy = tl.cos(y)
    sy = tl.sin(y)
    px_real = x * cy
    px_imag = x * sy

    # polar_y = y * (cos(x) + i sin(x))
    #   real = y * cos(x), imag = y * sin(x)
    cx = tl.cos(x)
    sx = tl.sin(x)
    py_real = y * cx
    py_imag = y * sx

    # complex nonzero iff real != 0 OR imag != 0
    px_nonzero = (px_real != 0) | (px_imag != 0)
    py_nonzero = (py_real != 0) | (py_imag != 0)

    result = (px_nonzero | py_nonzero).to(tl.int8)

    tl.store(OUT + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, polar_input1, polar_input2):
        super().__init__()
        self.polar_input1 = polar_input1
        self.polar_input2 = polar_input2

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        n_elements = x.numel()

        BLOCK_SIZE = 1024
        # grid sized to cover all elements; each program handles BLOCK_SIZE
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _polar_logor_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.randn(16, 3, 256, 256)
    y = torch.randn(16, 3, 256, 256)
    return [x, y]


def get_init_inputs():
    return [1, 1]
