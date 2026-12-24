import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_multiply_kernel(x_ptr, mul_ptr, out_ptr,
                                batch_size, height, width,
                                BLOCK_B: tl.constexpr,
                                BLOCK_H: tl.constexpr,
                                BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    # out[b, h, w] = x[b, w, h] * mul[b, w, h]
    # x is (batch, height, width) = (B, H, W); we index x[b, w, h]
    # mul is (batch, width, height) = (B, W, H); we index mul[b, w, h]
    # out is (batch, width, height) = (B, W, H)

    # Grid over batch * width_tiles * height_tiles
    # Each program handles a BLOCK_W x BLOCK_H tile in (w, h) space for one batch
    w_tiles = tl.cdiv(width, BLOCK_W)
    h_tiles = tl.cdiv(height, BLOCK_H)

    b = pid // (w_tiles * h_tiles)
    rem = pid % (w_tiles * h_tiles)
    w_tile = rem // h_tiles
    h_tile = rem % h_tiles

    w_off = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)
    h_off = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)

    w_mask = w_off < width
    h_mask = h_off < height
    mask = w_mask[:, None] & h_mask[None, :]

    # x[b, w, h]: x is (B, H, W) so x[b, w, h] = x_ptr[b * H * W + w * H + h]
    # Wait: x is (batch, height, width) = (B, H, W)
    # x[b, i, j] where i is height dim, j is width dim
    # We need x[b, w, h] meaning x at height-index=w, width-index=h
    # x_ptr[b * H * W + w * W + h]
    x_val = tl.load(x_ptr + b * height * width + w_off[:, None] * width + h_off[None, :],
                     mask=mask, other=0.0)

    # mul[b, w, h]: mul is (B, W, H)
    # mul_ptr[b * W * H + w * H + h]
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
        w_tiles = tl.cdiv(width, BLOCK_W)
        h_tiles = tl.cdiv(height, BLOCK_H)
        grid = (batch_size * w_tiles * h_tiles,)

        _transpose_multiply_kernel[grid](
            x, self.multiply_tensor, out,
            batch_size, height, width,
            BLOCK_B=1, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
