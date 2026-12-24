import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_max_scale_kernel(X, Out, scaling_factor,
                           H, W,
                           stride_n, stride_c,
                           BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    mask_h = offs_h < H
    mask_w = offs_w < W
    mask2d = mask_h[:, None] & mask_w[None, :]

    base = pid_n * stride_n + pid_c * stride_c
    ptrs = X + base + offs_h[:, None] * W + offs_w[None, :]

    x = tl.load(ptrs, mask=mask2d, other=0.0)

    # torch.tril on last two dims: element (h, w) kept if w <= h
    tril_mask = offs_w[None, :] <= offs_h[:, None]
    tril_x = tl.where(tril_mask, x, 0.0)

    # maximum(x, tril_x): below diag both x -> x; above diag max(x, 0)
    mx = tl.maximum(x, tril_x)

    out = mx * scaling_factor

    tl.store(Out + base + offs_h[:, None] * W + offs_w[None, :], out, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_channels, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.in_channels = in_channels

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty_like(x)

        BLOCK_H = 32
        BLOCK_W = 32

        grid = (N, C, triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))

        _tril_max_scale_kernel[grid](
            x, out, self.scaling_factor,
            H, W,
            C * H * W, H * W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
