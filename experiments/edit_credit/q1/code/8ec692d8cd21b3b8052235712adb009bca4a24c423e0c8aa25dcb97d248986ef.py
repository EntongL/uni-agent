import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(XP, Y,
                        B: tl.constexpr,
                        C: tl.constexpr,
                        H: tl.constexpr,
                        W: tl.constexpr,
                        NCHW: tl.constexpr,
                        HW: tl.constexpr,
                        NTILE: tl.constexpr,
                        BW: tl.constexpr,
                        MAXP: tl.constexpr):
    # Fixed 1D grid of MAXP programs (<= 65535, safe for Ascend coreDim). Each
    # program owns one (batch, h, tile) block; width columns inside the tile are
    # handled with tl.arange(0, BW). The per-channel max over the full row is a
    # tile-associative max, so tiles are folded in with a running max + index
    # accumulator. torch.argmax is first-max over channels; strict-greater with
    # ascending index keeps the smallest channel on exact ties. Every load offset
    # is non-negative (masked `other` never touches memory).
    pid = tl.program_id(0)
    t = pid % NTILE
    row = pid // NTILE
    h = row % H
    b = row // H

    offs = tl.arange(0, BW)
    ci = tl.arange(0, C)
    wm = (t * BW + offs) < W

    base = b * NCHW + h * W + t * BW
    rbest = tl.full([C], float('-inf'), tl.float32)
    ridx = tl.zeros([C], tl.int32)
    for k in tl.static_range(NTILE):
        if k < t:
            v = tl.load(XP + b * NCHW + h * W + k * BW + ci[:, None] * HW + offs[None, :],
                        mask=wm[None, :], other=float('-inf'))
            cm = tl.max(v, axis=1)
            sel = cm > rbest
            rbest = tl.where(sel, cm, rbest)
            ridx = tl.where(sel, ci, ridx)
    v = tl.load(XP + base + ci[:, None] * HW + offs[None, :],
                mask=wm[None, :], other=float('-inf'))
    cm = tl.max(v, axis=1)
    sel = cm > rbest
    rbest = tl.where(sel, cm, rbest)
    ridx = tl.where(sel, ci, ridx)

    bi = tl.max(ridx)                 # scalar winning channel
    best = tl.max(rbest)              # scalar winning value
    pi = 3.14159265358979323846264338327950288
    sa = tl.sin(pi * best)
    denom = pi * bi.to(tl.float32)
    s = tl.where(bi == 0, 1.0, sa / denom)

    tl.store(Y + row * W + t * BW + offs, s, mask=wm)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x = x.contiguous()
        y = torch.empty((B, H, W), device=x.device, dtype=x.dtype)
        BW = 64
        NTILE = triton.cdiv(W, BW)
        rows = B * H
        MAXP = rows * NTILE
        if MAXP > 65535:
            MAXP = 65535
        _argmax_sinc_kernel[(MAXP,)](
            x, y, B=B, C=C, H=H, W=W, NCHW=C * H * W, HW=H * W,
            NTILE=NTILE, BW=BW, MAXP=MAXP)
        return y
