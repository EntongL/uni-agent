import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_amax_kernel(x_ptr, out_ptr, C, HW, BLOCK: tl.constexpr):
    # x: [B, C, H, W]; C is even. GLU splits channels in half.
    # out[b] = max over c in [0, C/2) of x[b, c, :] * sigmoid(x[b, c + C/2, :])
    b = tl.program_id(0)
    half = C // 2
    acc = tl.full([1], float('-inf'), dtype=tl.float32)
    for c0 in range(0, half, BLOCK):
        c = c0 + tl.arange(0, BLOCK)
        mask = c < half
        a = tl.load(x_ptr + (b * C + c) * HW, mask=mask, other=0.0)
        g = tl.load(x_ptr + (b * C + c + half) * HW, mask=mask, other=0.0)
        # a and g are vectors of length BLOCK; each element is a channel.
        # We need max over the whole H*W for each channel, then combine.
        # But HW is large; load full channel vectors.
        # Instead treat as 2D: load [BLOCK, HW] tiles.
        pass
    # Fallback: do it in a single 2D load per channel block.
    # Recompute properly below.


@triton.jit
def _glu_amax_kernel2(x_ptr, out_ptr, B, C, HW, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    half = C // 2
    acc = tl.full([1], float('-inf'), dtype=tl.float32)
    for c0 in range(0, half, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        cmask = c < half
        for hw0 in range(0, HW, BLOCK_HW):
            hw = hw0 + tl.arange(0, BLOCK_HW)
            hmask = hw < HW
            mask = cmask[:, None] & hmask[None, :]
            a = tl.load(x_ptr + (b * C + c)[:, None] * HW + hw[None, :],
                        mask=mask, other=0.0)
            g = tl.load(x_ptr + (b * C + c + half)[:, None] * HW + hw[None, :],
                        mask=mask, other=0.0)
            y = a * tl.sigmoid(g)
            acc = tl.maximum(acc, tl.max(y, axis=1))
    tl.store(out_ptr + b, tl.max(acc))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty(B, dtype=x.dtype, device=x.device)
        BLOCK_C = 32
        BLOCK_HW = 1024
        grid = (B,)
        _glu_amax_kernel2[grid](x, out, B, C, HW,
                                BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
