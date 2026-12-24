import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_glu_kernel(X, OUT,
                     M, H,  # M rows, H = half width (output cols)
                     BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rh = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)

    # input last dim width = 2*H
    # left half at col rh, right half at col H + rh
    offs_l = rm[:, None] * (2 * H) + rh[None, :]
    offs_r = rm[:, None] * (2 * H) + (H + rh)[None, :]

    mask_m = (rm < M)[:, None]
    mask_h = (rh < H)[None, :]
    mask = mask_m & mask_h

    a = tl.load(X + offs_l, mask=mask)
    b = tl.load(X + offs_r, mask=mask)

    a = tl.ceil(a)
    b = tl.ceil(b)

    # GLU: a * sigmoid(b)
    sigmoid_b = tl.sigmoid(b)
    res = a * sigmoid_b

    offs_out = rm[:, None] * H + rh[None, :]
    tl.store(OUT + offs_out, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, W = x.shape  # W = full width, H = W//2
        H = W // 2
        out = torch.empty((M, H), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_H = 16

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(H, BLOCK_H))
        _ceil_glu_kernel[grid](x, out, M, H, BLOCK_M=BLOCK_M, BLOCK_H=BLOCK_H)
        return out
