import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_reshape_kernel(X, OUT, B, H, W,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < H
    mask_n = offs_n < W
    mask2d = mask_m[:, None] & mask_n[None, :]

    # load from x[b, m, n]
    x_ptrs = X + pid_b * (H * W) + offs_m[:, None] * W + offs_n[None, :]
    xval = tl.load(x_ptrs, mask=mask2d, other=0.0)

    # triu: keep where n >= m
    triu_mask = (offs_n[None, :] >= offs_m[:, None]) & mask2d
    res = tl.where(triu_mask, xval, 0.0)

    # store to out[b, m*W + n]
    out_off = offs_m[:, None] * W + offs_n[None, :]
    out_ptrs = OUT + pid_b * (H * W) + out_off
    tl.store(out_ptrs, res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W = x.shape
        out = torch.empty((B, H * W), device=x.device, dtype=x.dtype)
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(H, BLOCK_M), triton.cdiv(W, BLOCK_N), B)
        _triu_reshape_kernel[grid](x, out, B, H, W,
                                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
