import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu6_triu_kernel(
    X_ptr, OUT_ptr,
    HH, WW,             # spatial row count (H) and col count (W)
    PLANE_STRIDE,       # element stride between (b,c) planes = H*W
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    pid_bc = tl.program_id(0)   # over batch*channels
    pid_i = tl.program_id(1)    # tile over rows i
    pid_j = tl.program_id(2)    # tile over cols j

    plane_base = pid_bc * PLANE_STRIDE

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    mi = offs_i < HH
    mj = offs_j < WW
    mask2d = mi[:, None] & mj[None, :]

    # idx = plane_base + i*W + j
    idx = plane_base + offs_i[:, None] * WW + offs_j[None, :]
    x = tl.load(X_ptr + idx, mask=mask2d, other=0.0)

    # relu6
    r6 = tl.minimum(tl.maximum(x, 0.0), 6.0)

    # triu diagonal=1 on (H,W): keep where col(j) > row(i)
    keep = (offs_j[None, :] > offs_i[:, None])
    out = tl.where(keep, r6, 0.0)

    tl.store(OUT_ptr + idx, out, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)

        BLOCK_I = 32
        BLOCK_J = 32

        plane_stride = H * W
        grid = (B * C, triton.cdiv(H, BLOCK_I), triton.cdiv(W, BLOCK_J))
        _relu6_triu_kernel[grid](
            x, out,
            H, W,
            plane_stride,
            BLOCK_I=BLOCK_I,
            BLOCK_J=BLOCK_J,
        )
        return out
