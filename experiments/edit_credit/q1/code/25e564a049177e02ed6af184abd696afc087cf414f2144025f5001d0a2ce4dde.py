import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_max_scale_kernel(x_ptr, out_ptr,
                           IC, H, W,
                           BM: tl.constexpr, BN: tl.constexpr,
                           SCALE):
    b = tl.program_id(0)
    c = tl.program_id(1)
    hp = tl.program_id(2)
    wp = tl.program_id(3)

    offs_m = hp * BM + tl.arange(0, BM)
    offs_n = wp * BN + tl.arange(0, BN)

    mask_m = offs_m < H
    mask_n = offs_n < W

    base = (b * IC + c) * (H * W)
    ptrs = x_ptr + base + offs_m[:, None] * W + offs_n[None, :]
    x = tl.load(ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0)

    keep = (offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]
    res = tl.where(keep, x, 0.0) * SCALE
    tl.store(out_ptr + base + offs_m[:, None] * W + offs_n[None, :],
             res, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        BM = 16
        BN = 16
        grid = (B, C, triton.cdiv(H, BM), triton.cdiv(W, BN))
        _tril_max_scale_kernel[grid](
            x, out, C, H, W, BM=BM, BN=BN, SCALE=self.scaling_factor,
        )
        return out
