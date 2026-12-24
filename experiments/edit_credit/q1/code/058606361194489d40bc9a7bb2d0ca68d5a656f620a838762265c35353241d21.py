import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_2d_kernel(X, Y, H, W,
                         W_TILES,
                         BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_bc = tl.program_id(0)
    pid_hw = tl.program_id(1)

    pid_h = pid_hw // W_TILES
    pid_w = pid_hw % W_TILES

    r_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    r_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    base = pid_bc * (H * W)
    off = base + r_h[:, None] * W + r_w[None, :]
    mask = (r_h[:, None] < H) & (r_w[None, :] < W)

    x = tl.load(X + off, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    keep = (r_h[:, None] >= r_w[None, :]) & mask
    x = tl.where(keep, x, 0.0)
    tl.store(Y + off, x, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            B, C, H, W = x.shape
            x = x.contiguous()
            y = torch.empty_like(x)
            xv = x.view(B * C, H, W)
            yv = y.view(B * C, H, W)
            BC = B * C
            BH = 32
            BW = 32
            w_tiles = triton.cdiv(W, BW)
            h_tiles = triton.cdiv(H, BH)
            grid = (BC, h_tiles * w_tiles)
            _relu_tril_2d_kernel[grid](xv, yv, H, W, w_tiles, BH, BW)
            return y
        else:
            x = x.contiguous()
            M, N = x.shape
            y = torch.empty_like(x)
            BH = 64
            BW = 64
            w_tiles = triton.cdiv(N, BW)
            h_tiles = triton.cdiv(M, BH)
            grid = (1, h_tiles * w_tiles)
            _relu_tril_2d_kernel[grid](x, y, M, N, w_tiles, BH, BW)
            return y
