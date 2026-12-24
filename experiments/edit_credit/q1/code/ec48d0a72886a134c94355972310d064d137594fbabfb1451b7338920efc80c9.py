import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_deg2rad_kernel(X, Out,
                        B, F_half, HW,
                        TOTAL,  # B * F_half * HW
                        BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0) * BLOCK_SIZE
    block_offset = block_start + tl.arange(0, BLOCK_SIZE)
    mask = block_offset < TOTAL

    # decode flat index over (B, F_half, HW) into (b, fh, hwflat)
    hw_idx = block_offset % HW
    bf_div = block_offset // HW          # b * F_half + fh
    fh = bf_div % F_half
    b = bf_div // F_half

    # x[b, fh, h, w] and x[b, fh + F_half, h, w]
    # X is (B, F, H, W); element offset for [b, fhCol, h, w]:
    # ((b * F + fhCol) * H + h) * W + w  ; HW = H*W, rowblock hwflat within [b,fhCol] block
    row_base_a = ((b * (2 * F_half)) + fh) * HW + hw_idx
    row_base_b = ((b * (2 * F_half)) + (fh + F_half)) * HW + hw_idx

    a = tl.load(X + row_base_a, mask=mask)
    bb = tl.load(X + row_base_b, mask=mask)

    y = a * tl.sigmoid(bb) * (3.141592653589793 / 180.0)
    tl.store(Out + block_offset, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.F_half = in_features // 2

    def forward(self, x):
        B, F, H, W = x.shape
        HW = H * W
        F_half = self.F_half
        out = torch.empty((B, F_half, H, W), device=x.device, dtype=x.dtype)
        TOTAL = B * F_half * HW
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(TOTAL, BLOCK_SIZE),)
        _glu_deg2rad_kernel[grid](x, out, B, F_half, HW, TOTAL,
                                  BLOCK_SIZE=BLOCK_SIZE)
        return out
