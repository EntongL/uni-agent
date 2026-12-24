import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_multiply_kernel(x_ptr, mul_ptr, out_ptr,
                                height, width,
                                BLOCK_H: tl.constexpr,
                                BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    # out[b, w, h] = x[b, w, h] * mul[b, w, h]
    # x is (B, H, W): x[b, i, j] = x_ptr[b * H * W + i * W + j]
    # We need x[b, w_idx, h_idx] = x_ptr[b * H * W + w_idx * W + h_idx]
    # mul is (B, W, H): mul[b, w_idx, h_idx] = mul_ptr[b * W * H + w_idx * H + h_idx]
    # out is (B, W, H): out[b, w_idx, h_idx] = out_ptr[b * W * H + w_idx * H + h_idx]

    w_tiles = (width + BLOCK_W - 1) // BLOCK_W
    h_tiles = (height + BLOCK_H - 1) // BLOCK_H

    b = pid // (w_tiles * h_tiles)
    rem = pid % (w_tiles * h_tiles)
    w_tile = rem // h_tiles
    h_tile = rem % h_tiles

    w_off = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)
    h_off = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)

    w_mask = w_off < width
    h_mask = h_off < height
    mask = w_mask[:, None] & h_mask[None, :]

    # x[b, w, h]: x is (B, H, W), so x[b, w, h] = x_ptr[b * H * W + w * W + h]
    x_val = tl.load(x_ptr + b * height * width + w_off[:, None] * width + h_off[None, :],
                     mask=mask, other=0.0)

    # mul[b, w, h]: mul is (B, W, H)
    mul_val = tl.load(mul_ptr + b * width * height + w_off[:, None] * height + h_off[None, :],
                       mask=mask, other=0.0)

    result = x_val * mul_val

    # out[b, w, h]: out is (B, W, H)
    tl.store(out_ptr + b * width * height + w_off[:, None] * height + h_off[None, :],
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

        BLOCK_W = 32
        BLOCK_H = 32
        w_tiles = (width + BLOCK_W - 1) // BLOCK_W
        h_tiles = (height + BLOCK_H - 1) // BLOCK_H
        grid = (batch_size * w_tiles * h_tiles,)

        _transpose_multiply_kernel[grid](
            x, self.multiply_tensor, out,
            height, width,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
