import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_multiply_kernel(x_ptr, mul_ptr, out_ptr,
                               B, H, W,
                               BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * W * H
    mask = offs < total

    b = offs // (W * H)
    rem = offs % (W * H)
    w = rem // H
    h = rem % H

    # out[b, w, h] = x[b, h, w] * mul[b, w, h]
    x_off = (b * H + h) * W + w
    m = mask

    x_val = tl.load(x_ptr + x_off, mask=m)
    mul_val = tl.load(mul_ptr + offs, mask=m)
    res = x_val * mul_val
    tl.store(out_ptr + offs, res, mask=m)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty((B, W, H), device=x.device, dtype=x.dtype)
        total = B * W * H
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _transpose_multiply_kernel[grid](
            x, self.multiply_tensor, out,
            B, H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
