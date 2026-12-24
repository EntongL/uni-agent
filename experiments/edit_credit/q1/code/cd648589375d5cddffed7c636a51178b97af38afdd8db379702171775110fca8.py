import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_multiply_kernel(x_ptr, mul_ptr, out_ptr,
                                height, width,
                                BLOCK_I: tl.constexpr,
                                BLOCK_J: tl.constexpr):
    pid = tl.program_id(0)
    # out[b, i, j] = x[b, j, i] * mul[b, i, j]
    # x is (B, H, W): x[b, j, i] = x_ptr[b * H * W + j * W + i]
    # mul is (B, W, H): mul[b, i, j] = mul_ptr[b * W * H + i * H + j]
    # out is (B, W, H): out[b, i, j] = out_ptr[b * W * H + i * H + j]
    # Here i ranges over [0, width), j ranges over [0, height)

    i_tiles = (width + BLOCK_I - 1) // BLOCK_I
    j_tiles = (height + BLOCK_J - 1) // BLOCK_J

    b = pid // (i_tiles * j_tiles)
    rem = pid % (i_tiles * j_tiles)
    i_tile = rem // j_tiles
    j_tile = rem % j_tiles

    i_off = i_tile * BLOCK_I + tl.arange(0, BLOCK_I)
    j_off = j_tile * BLOCK_J + tl.arange(0, BLOCK_J)

    i_mask = i_off < width
    j_mask = j_off < height
    mask = i_mask[:, None] & j_mask[None, :]

    # x[b, j, i] = x_ptr[b * H * W + j * W + i]
    # j is the row index in x's second dim (size H), i is column index in x's third dim (size W)
    # x_ptr[b * H * W + j_off * W + i_off]
    # j_off ranges over height dim, i_off ranges over width dim
    x_val = tl.load(x_ptr + b * height * width + j_off[None, :] * width + i_off[:, None],
                     mask=mask, other=0.0)

    # mul[b, i, j] = mul_ptr[b * W * H + i * H + j]
    mul_val = tl.load(mul_ptr + b * width * height + i_off[:, None] * height + j_off[None, :],
                       mask=mask, other=0.0)

    result = x_val * mul_val

    # out[b, i, j] = out_ptr[b * W * H + i * H + j]
    tl.store(out_ptr + b * width * height + i_off[:, None] * height + j_off[None, :],
             result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        out = torch.empty((x.shape[0], x.shape[2], x.shape[1]), device=x.device, dtype=x.dtype)
        batch_size = x.shape[0]
        height = x.shape[1]
        width = x.shape[2]

        BLOCK_I = 32
        BLOCK_J = 32
        i_tiles = (width + BLOCK_I - 1) // BLOCK_I
        j_tiles = (height + BLOCK_J - 1) // BLOCK_J
        grid = (batch_size * i_tiles * j_tiles,)

        _transpose_multiply_kernel[grid](
            x, self.multiply_tensor, out,
            height, width,
            BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J,
        )
        return out
