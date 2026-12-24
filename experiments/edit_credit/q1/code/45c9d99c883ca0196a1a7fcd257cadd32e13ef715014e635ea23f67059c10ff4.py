import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_isinf_kernel(X, Out,
                      M, H,          # rows, half-width (inner half size)
                      BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr):
    row0 = tl.program_id(0) * BLOCK_M
    col0 = tl.program_id(1) * BLOCK_H
    rm = row0 + tl.arange(0, BLOCK_M)
    rh = col0 + tl.arange(0, BLOCK_H)
    mask_m = rm < M
    mask_h = rh < H
    mask = mask_m[:, None] & mask_h[None, :]
    # left half at [rm, rh], right half at [rm, rh + H]
    base = X + rm[:, None] * (2 * H) + rh[None, :]
    x_left = tl.load(base, mask=mask)
    x_right = tl.load(base + H, mask=mask)
    sig = tl.sigmoid(x_right)
    prod = x_left * sig
    out_isinf = tl.isinf(prod)
    obase = Out + rm[:, None] * H + rh[None, :]
    tl.store(obase, out_isinf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, W = x.shape
        H = W // 2
        out = torch.empty((M, H), device=x.device, dtype=torch.bool)
        BLOCK_M = 16
        BLOCK_H = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(H, BLOCK_H))
        _glu_isinf_kernel[grid](x, out, M, H, BLOCK_M=BLOCK_M, BLOCK_H=BLOCK_H)
        return out
