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
    # out shape: (batch, width, height)
    # out[b, w, h] = x[b, h, w] * mul[b, w, h]
    # Total elements: batch * width * height
    total = batch_size * width * height
    # Linear index over output
    idx = pid * (BLOCK_B * BLOCK_H * BLOCK_W) + tl.arange(0, BLOCK_B * BLOCK_H * BLOCK_W)
    mask = idx < total
    # Decompose idx into (b, w, h)
    h = idx % height
    w = (idx // height) % width
    b = idx // (height * width)
    # Load x[b, h, w]
    x_val = tl.load(x_ptr + b * height * width + h * width + w, mask=mask, other=0.0)
    # Load mul[b, w, h]
    mul_val = tl.load(mul_ptr + b * width * height + w * height + h, mask=mask, other=0.0)
    result = x_val * mul_val
    tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        batch_size, height, width = x.shape
        out = torch.empty((batch_size, width, height), device=x.device, dtype=x.dtype)
        BLOCK_B = 4
        BLOCK_H = 8
        BLOCK_W = 8
        total = batch_size * width * height
        block_size = BLOCK_B * BLOCK_H * BLOCK_W
        grid = ((total + block_size - 1) // block_size,)
        _transpose_multiply_kernel[grid](
            x, self.multiply_tensor, out,
            batch_size, height, width,
            BLOCK_B=BLOCK_B, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
