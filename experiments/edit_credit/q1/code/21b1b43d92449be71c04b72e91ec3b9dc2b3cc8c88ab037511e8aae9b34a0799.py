import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_multiply_kernel(x_ptr, mult_ptr, out_ptr,
                               batch_size, height, width,
                               BLOCK_B: tl.constexpr,
                               BLOCK_H: tl.constexpr,
                               BLOCK_W: tl.constexpr):
    # x: (batch, height, width)
    # multiply_tensor: (batch, width, height)
    # result[b, w, h] = x[b, h, w] * mult[b, w, h]
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    # Each program handles a tile of the (width, height) output space
    # for one batch element.
    w_off = pid_hw * BLOCK_W + tl.arange(0, BLOCK_W)
    h_off = tl.arange(0, BLOCK_H)

    # Load x tile: x[b, h, w] -> shape (BLOCK_H, BLOCK_W)
    x_tile = tl.load(x_ptr + pid_b * height * width
                      + h_off[:, None] * width
                      + w_off[None, :])

    # Load mult tile: mult[b, w, h] -> shape (BLOCK_W, BLOCK_H)
    mult_tile = tl.load(mult_ptr + pid_b * width * height
                        + w_off[:, None] * height
                        + h_off[None, :])

    # result[b, w, h] = x[b, h, w] * mult[b, w, h]
    result = x_tile.T * mult_tile

    # Store result: (batch, width, height)
    tl.store(out_ptr + pid_b * width * height
             + w_off[:, None] * height
             + h_off[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        batch_size, height, width = x.shape
        out = torch.empty((batch_size, width, height),
                          device=x.device, dtype=x.dtype)

        BLOCK_B = 1
        BLOCK_H = 32
        BLOCK_W = 32

        grid = (batch_size, (width // BLOCK_W) * (height // BLOCK_H))

        _transpose_multiply_kernel[(grid,)](
            x, self.multiply_tensor, out,
            batch_size, height, width,
            BLOCK_B=BLOCK_B,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
