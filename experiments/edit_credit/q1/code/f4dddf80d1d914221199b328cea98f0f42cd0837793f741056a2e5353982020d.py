import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_triu_2d_kernel(
    X, OUT,
    BC, H, W,          # BC = B*C planes; each plane is an HxW matrix
    BI: tl.constexpr, BJ: tl.constexpr,
):
    ti = tl.program_id(0)      # i-tile within H
    tj = tl.program_id(1)      # j-tile within W
    bc = tl.program_id(2)      # plane index in [0, BC)

    i0 = ti * BI
    j0 = tj * BJ

    ri = i0 + tl.arange(0, BI)          # [BI] global row i
    cj = j0 + tl.arange(0, BJ)          # [BJ] global col j

    mask_i = ri < H
    mask_j = cj < W

    base = (bc * H) * W
    ptrs = base + ri[:, None] * W + cj[None, :]
    m2 = mask_i[:, None] & mask_j[None, :]

    vals = tl.load(X + ptrs, mask=m2, other=0.0)
    vals = tl.maximum(tl.minimum(vals, 6.0), 0.0)
    keep = (cj[None, :] > ri[:, None])     # triu diagonal=1 on (H,W): keep j > i
    vals = tl.where(keep, vals, 0.0)
    tl.store(OUT + ptrs, vals, mask=m2)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        BC = B * C

        BI = 32
        BJ = 32
        ti_n = triton.cdiv(H, BI)
        tj_n = triton.cdiv(W, BJ)

        grid = (ti_n, tj_n, BC)
        _relu6_triu_2d_kernel[grid](
            x, out,
            BC, H, W,
            BI, BJ,
        )
        return out
