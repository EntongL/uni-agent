import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_fp32(x):
    # Exact sign of a float32 value: -1 if < 0, +1 if > 0, +0 if == 0.
    # fp32 has no negative zero, so +0.0 == 0.0 is exact for zero values.
    return tl.where(x < 0.0, tl.full((), -1.0, x.dtype),
                    tl.where(x > 0.0, tl.full((), 1.0, x.dtype),
                             tl.zeros((), x.dtype)))


@triton.jit
def _pad_sign_kernel(
    x_ptr, y_ptr,
    N, H, W,           # source spatial dims (rows=CH, cols=W)
    H2, W2,            # padded spatial dims (H + PT + PB, W + PL + PR)
    PT, PB, PL, PR,    # pad top, bottom, left, right
    stride_nb, stride_nch, stride_nw,
    stride_yb, stride_ych, stride_yw,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_r = tl.program_id(1)
    pid_c = tl.program_id(2)

    r0 = pid_r * BLOCK_R
    c0 = pid_c * BLOCK_C
    r = r0 + tl.arange(0, BLOCK_R)
    c = c0 + tl.arange(0, BLOCK_C)

    in_src_r = (r >= PT) & (r < PT + H)
    in_src_c = (c >= PL) & (c < PL + W)
    mask = in_src_r & in_src_c

    # map padded coords -> source coords (clamp index into [0, H-1] / [0, W-1])
    sr = tl.where(in_src_r, r - PT, 0)
    sc = tl.where(in_src_c, c - PL, 0)

    x_off = (pid_n.to(tl.int64) * stride_nb
             + sr.to(tl.int64) * stride_nch
             + sc.to(tl.int64) * stride_nw)
    xv = tl.load(x_ptr + x_off, mask=mask, other=0.0)
    sv = _sign_fp32(xv)

    y_off = (pid_n.to(tl.int64) * stride_yb
             + r.to(tl.int64) * stride_ych
             + c.to(tl.int64) * stride_yw)
    tl.store(y_ptr + y_off, sv)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        (pl, pr, pt, pb) = tuple(int(v) for v in value)
        self.pl = pl
        self.pr = pr
        self.pt = pt
        self.pb = pb

    def forward(self, x):
        B, C, H, W = x.shape
        pt, pb, pl, pr = self.pt, self.pb, self.pl, self.pr
        H2 = H + pt + pb
        W2 = W + pl + pr

        y = torch.empty((B, C, H2, W2), dtype=x.dtype, device=x.device)

        x = x.contiguous()
        y = y.contiguous()

        BR = 32
        BC = 64
        grid = (B, triton.cdiv(H2, BR), triton.cdiv(W2, BC))

        _pad_sign_kernel[grid](
            x, y,
            N=H, H=H, W=W,
            H2=H2, W2=W2,
            PT=pt, PB=pb, PL=pl, PR=pr,
            stride_nb=x.stride(0), stride_nch=x.stride(1), stride_nw=x.stride(2),
            stride_yb=y.stride(0), stride_ych=y.stride(1), stride_yw=y.stride(2),
            BLOCK_R=BR, BLOCK_C=BC,
        )
        return y
