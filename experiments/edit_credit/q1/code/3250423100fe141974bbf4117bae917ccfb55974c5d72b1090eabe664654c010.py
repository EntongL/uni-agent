import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_4d_kernel(X, Y, C, H, W,
                         BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    r_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    r_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    base = pid_b * (C * H * W) + pid_c * (H * W)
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
            BH = 32
            BW = 32
            grid = (B, C, triton.cdiv(H, BH), triton.cdiv(W, BW))
            _relu_tril_4d_kernel[grid](x, y, C, H, W, BH, BW)
            return y
        else:
            x = x.contiguous()
            M, N = x.shape
            y = torch.empty_like(x)
            BH = 64
            BW = 64
            grid = (1, 1, triton.cdiv(M, BH), triton.cdiv(N, BW))
            _relu_tril_4d_kernel[grid](x, y, 1, M, N, BH, BW)
            return y
