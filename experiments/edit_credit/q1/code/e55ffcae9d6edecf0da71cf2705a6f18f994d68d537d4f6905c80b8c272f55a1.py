import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_multiply_kernel(x_ptr, mul_ptr, out_ptr,
                                N, W, H,
                                BLOCK_N: tl.constexpr, BLOCK_W: tl.constexpr, BLOCK_H: tl.constexpr):
    # x: (N, H, W); out[n, w, h] = x[n, h, w] * mul[n, w, h]
    n0 = tl.program_id(0)
    w0 = tl.program_id(1)
    h0 = tl.program_id(2)
    # x indices: n, h, w
    h_off = h0 * BLOCK_H + tl.arange(0, BLOCK_H)
    w_off = w0 * BLOCK_W + tl.arange(0, BLOCK_W)
    n_off = n0 * BLOCK_N + tl.arange(0, BLOCK_N)
    h_mask = h_off < H
    w_mask = w_off < W
    n_mask = n_off < N
    # load x tile: (BLOCK_N, BLOCK_H, BLOCK_W)
    x = tl.load(x_ptr + n_off[:, None, None] * H * W
                        + h_off[None, :, None] * W
                        + w_off[None, None, :],
                mask=n_mask[:, None, None] & h_mask[None, :, None] & w_mask[None, None, :],
                other=0.0)
    # mul tile: (BLOCK_N, BLOCK_W, BLOCK_H)
    mul = tl.load(mul_ptr + n_off[:, None, None] * W * H
                         + w_off[None, :, None] * H
                         + h_off[None, None, :],
                  mask=n_mask[:, None, None] & w_mask[None, :, None] & h_mask[None, None, :],
                  other=0.0)
    result = tl.trans(x, (0, 2, 1)) * mul
    tl.store(out_ptr + n_off[:, None, None] * W * H
                        + w_off[None, :, None] * H
                        + h_off[None, None, :],
             result,
             mask=n_mask[:, None, None] & w_mask[None, :, None] & h_mask[None, None, :])


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        x = x.contiguous()
        N, H, W = x.shape
        out = torch.empty((N, W, H), device=x.device, dtype=x.dtype)
        BLOCK_N = 4
        BLOCK_W = 32
        BLOCK_H = 32
        grid = (N // BLOCK_N, W // BLOCK_W, H // BLOCK_H)
        _transpose_multiply_kernel[grid](x, self.multiply_tensor, out,
                                         N, W, H,
                                         BLOCK_N=BLOCK_N, BLOCK_W=BLOCK_W, BLOCK_H=BLOCK_H)
        return out
