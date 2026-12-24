import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_isinf_kernel(X, OUT,
                      M, H,  # H = half width
                      BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)

    x_base = X + offs_m[:, None] * (2 * H) + offs_h[None, :]
    xp = tl.load(x_base)
    yp = tl.load(x_base + H)

    y = xp * tl.sigmoid(yp)
    infmask = tl.isinf(y)
    out_ptr = OUT + offs_m[:, None] * H + offs_h[None, :]
    tl.store(out_ptr, infmask)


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
