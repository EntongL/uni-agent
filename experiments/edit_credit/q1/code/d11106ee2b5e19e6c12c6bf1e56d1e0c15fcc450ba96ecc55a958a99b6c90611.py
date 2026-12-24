import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_reshape_kernel(X, OUT,
                         B, H, W,
                         BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    b = tl.program_id(0)
    h_block = tl.program_id(1)

    h0 = h_block * BLOCK_H
    offs_h = h0 + tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)

    x_base = X + b * (H * W)
    mask_h = offs_h < H
    mask_w = offs_w < W
    mask2d = mask_h[:, None] & mask_w[None, :]

    ptrs = x_base + offs_h[:, None] * W + offs_w[None, :]
    x = tl.load(ptrs, mask=mask2d, other=0.0)

    # upper triangle: keep where col >= row
    triu_mask = offs_w[None, :] >= offs_h[:, None]
    x = tl.where(triu_mask & mask2d, x, 0.0)

    # store to OUT[b, h*W + w]
    out_ptrs = OUT + b * (H * W) + offs_h[:, None] * W + offs_w[None, :]
    tl.store(out_ptrs, x, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W = x.shape
        out = torch.empty((B, H * W), device=x.device, dtype=x.dtype)
        BLOCK_H = 32
        BLOCK_W = max(triton.next_power_of_2(W), 1)
        # ensure BLOCK_W covers W; W may not be power of 2
        # We handle masking via mask_w. But BLOCK_W must be >= W for arange coverage.
        if BLOCK_W < W:
            BLOCK_W = triton.next_power_of_2(W)
        grid = (B, triton.cdiv(H, BLOCK_H))
        _triu_reshape_kernel[grid](x, out, B, H, W,
                                   BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
