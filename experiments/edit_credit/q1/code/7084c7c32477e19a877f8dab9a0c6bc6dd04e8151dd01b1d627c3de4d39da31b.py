import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_mul_kernel(X, MUL, OUT,
                          B, H, W,
                          BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    wi = tl.program_id(1)
    hi = tl.program_id(2)

    offs_w = wi * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_h = hi * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = (offs_w[:, None] < W) & (offs_h[None, :] < H)

    # x has shape (B, H, W). Transpose dims 1,2 -> (B, W, H).
    # out[b, w, h] = x[b, h, w] * mul[b, w, h]
    x_ptr = X + b * H * W + offs_h[None, :] * W + offs_w[:, None]
    x = tl.load(x_ptr, mask=mask, other=0.0)

    mul_ptr = MUL + b * W * H + offs_w[:, None] * H + offs_h[None, :]
    m = tl.load(mul_ptr, mask=mask, other=0.0)

    out_ptr = OUT + b * W * H + offs_w[:, None] * H + offs_h[None, :]
    tl.store(out_ptr, x * m, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_shape = multiply_shape

    def forward(self, x, multiply_tensor=None):
        if multiply_tensor is None:
            multiply_tensor = self.multiply_tensor
        x = torch.transpose(x, self.dim0, self.dim1).contiguous()
        B, W, H = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = 16
        grid = (B, triton.cdiv(W, BLOCK_SIZE), triton.cdiv(H, BLOCK_SIZE))
        _transpose_mul_kernel[grid](x, multiply_tensor, out, B, H, W,
                                    BLOCK_SIZE=BLOCK_SIZE)
        return out
