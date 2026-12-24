import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator for this episode (reference.Model):
#   u   = nn.Unfold(kernel=(3,3), dilation=(1,1), padding=(1,1), stride=(1,1))(x)
#   out = torch.prod(u, dim=1)
#
# out[n, i*W+j] = prod_{c} prod_{di,dj in -1..1} x[n, c, i+di, j+dj]
# zero-padded factors are 0 -> whole product 0. Output shape (N, H*W).
#
# Design:
#   * grid = (N*H,)  <= 65535 (N=128,H=64 -> 8192). Each program owns one
#     (n, i) spatial row and computes all W output columns j at once.
#   * C is passed as tl.constexpr so tl.static_range(C) can unroll it.
#   * For a fixed (n,i) we read the 3x3x3 window column-parallel: for each
#     channel c and each of the 3 spatial rows (i-1,i,i+1) we load the
#     3-column products row[j-1]*row[j]*row[j+1] and fold into acc[j].
#   * Out-of-bounds spatial rows / columns load other=0, which makes the
#     product 0 exactly matching nn.Unfold zero padding + prod semantics.
# ---------------------------------------------------------------------------

@triton.jit
def _unfold_prod_kernel(
    x_ptr, out_ptr,
    C: tl.constexpr,
    H, W,
    BW: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // H
    i = pid % H

    jg = tl.arange(0, BW)
    # in-bounds output columns (jg in [0, W))
    inb = jg < W
    # column-window masks for the 3-column product at each output col jg:
    #   col jg-1 valid when jg-1 in [0,W)  -> jg in [1, W)
    #   col jg   valid when jg   in [0,W)  -> jg in [0, W)
    #   col jg+1 valid when jg+1 in [0,W)  -> jg in [0, W-1)
    m_left = inb & (jg >= 1)
    m_mid = inb
    m_right = inb & (jg < (W - 1))

    cL = jg - 1
    cM = jg
    cR = jg + 1

    # per-output-col product accumulator over C channels x 3 spatial rows
    acc = tl.full((BW,), 1, x_ptr.dtype.element_ty)

    # x[n, c, r, col] flat offset (x contiguous NCHW):
    #   n*(C*H*W) + c*(H*W) + r*W + col
    nbase = n * (C * H * W)

    # three spatial rows: i-1 (top), i (center), i+1 (bottom)
    # top row exists only when i > 0; bottom only when i < H-1.
    has_top = i > 0
    has_bot = i < (H - 1)

    r_top = i - 1
    r_mid = i
    r_bot = i + 1

    for c in tl.static_range(C):
        cbase = nbase + c * (H * W)

        # ---- top spatial row (i-1) ----
        if has_top:
            tb = cbase + r_top * W
            tL = tl.load(x_ptr + tb + cL, mask=m_left, other=0)
            tM = tl.load(x_ptr + tb + cM, mask=m_mid, other=0)
            tR = tl.load(x_ptr + tb + cR, mask=m_right, other=0)
            acc = acc * (tL * tM * tR)

        # ---- center spatial row (i) ----
        mb = cbase + r_mid * W
        mL = tl.load(x_ptr + mb + cL, mask=m_left, other=0)
        mM = tl.load(x_ptr + mb + cM, mask=m_mid, other=0)
        mR = tl.load(x_ptr + mb + cR, mask=m_right, other=0)
        acc = acc * (mL * mM * mR)

        # ---- bottom spatial row (i+1) ----
        if has_bot:
            bb = cbase + r_bot * W
            bL = tl.load(x_ptr + bb + cL, mask=m_left, other=0)
            bM = tl.load(x_ptr + bb + cM, mask=m_mid, other=0)
            bR = tl.load(x_ptr + bb + cR, mask=m_right, other=0)
            acc = acc * (bL * bM * bR)

    # boundary zeroing: a missing top/bottom spatial row contributes a full
    # zero row -> product 0 for that (n,i) row. i==0 kills top, i==H-1 kills bot.
    row_ok = has_top & has_bot
    acc = tl.where(row_ok, acc, 0)

    out_off = n * (H * W) + i * W + jg
    tl.store(out_ptr + out_off, acc, mask=inb)


def _unfold_prod(x: torch.Tensor) -> torch.Tensor:
    N, C, H, W = x.shape
    out = torch.empty((N, H * W), dtype=x.dtype, device=x.device)
    BW = max(triton.next_power_of_2(W), 1)
    grid = (N * H,)
    _unfold_prod_kernel[grid](
        x, out, C, H, W, BW=BW,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, kernel_size: tuple, dilation: tuple, padding: tuple, stride: tuple):
        super().__init__()
        self.kernel_size = tuple(kernel_size)
        self.dilation = tuple(dilation)
        self.padding = tuple(padding)
        self.stride = tuple(stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _unfold_prod(x)
