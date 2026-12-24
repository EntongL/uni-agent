import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_amax_kernel(x_ptr, out_ptr, C, HW, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    # x: [B, C, H, W]; C is even. GLU splits channels in half.
    # out[b] = max over c in [0, C/2) and hw of x[b, c, hw] * sigmoid(x[b, c + C/2, hw])
    b = tl.program_id(0)
    half = C // 2
    acc = tl.full([BLOCK_C], float('-inf'), dtype=tl.float32)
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
        _glu_amax_kernel[grid](x, out, C, HW,
                               BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
