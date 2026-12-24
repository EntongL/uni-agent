import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(x_ptr, idx_ptr, out_ptr,
                        B, D, W,
                        N, H,
                        TILE_B: tl.constexpr,
                        TILE_H: tl.constexpr,
                        TILE_W: tl.constexpr):
    pid = tl.program_id(0)

    pid_b = pid % B
    pid_r = pid // B

    pid_h = pid_r % H
    pid_n = pid_r // H

    b = pid_b
    n = pid_n
    h = pid_h

    offs_h = h * TILE_H + tl.arange(0, TILE_H)
    offs_w = tl.arange(0, TILE_W)
    idx2d = tl.load(idx_ptr + (b * N + n) * (H * W) + offs_h[:, None] * W + offs_w[None, :])

    x_row = (b * D + n) * W
    xcol = idx2d.to(tl.int64) * W
    offs = x_row + xcol[:, None] + offs_w[None, :]

    val = tl.load(x_ptr + offs) * 2.0

    o2d = (b * N + n) * (H * W) + offs_h[:, None] * W + offs_w[None, :]
    tl.store(out_ptr + o2d, val)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        out = torch.empty_like(indices, dtype=x.dtype)
        B, D, W = x.shape
        N, H = indices.shape[1], indices.shape[2]
        TILE_H = 16
        TILE_W = 32
        grid = (B * N * ((H + TILE_H - 1) // TILE_H),)
        _mul_gather_kernel[grid](x, indices, out, B, D, W, N, H,
                                 TILE_B=1, TILE_H=TILE_H, TILE_W=TILE_W)
        return out
