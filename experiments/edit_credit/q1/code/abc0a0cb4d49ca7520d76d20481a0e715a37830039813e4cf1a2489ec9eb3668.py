import torch
import torch.nn as nn
import triton
import triton.language as tl


def _np2(v):
    v = int(v)
    p = 1
    while p < v:
        p *= 2
    return p


@triton.jit
def _ps_mean_kernel(
    x_ptr, out_ptr,
    HW, W,
    C, r, PLANES,
    RH, RW,
    CIN_HW,
    invC,
    NP2C: tl.constexpr,   # host-computed power-of-2 block extents (compile-time)
    NP2P: tl.constexpr,
):
    # one program per (n, hy, hx); produce PLANES (= r*r) output pixels around (hy,hx).
    #   out[n, 0, hy*r + i, hx*r + j] = (1/C) * sum_{c=0}^{C-1} x[n, c*PLANES + i*r + j, hy, hx]
    n = tl.program_id(0)
    hy = tl.program_id(1)
    hx = tl.program_id(2)

    base_addr = x_ptr + n * CIN_HW + (hy * W + hx)   # points at x[n, 0, hy, hx]

    cc = tl.arange(0, NP2C)[:, None]                 # NP2C x 1
    mm = tl.arange(0, NP2P)[None, :]                 # 1 x NP2P
    chan_idx = cc * PLANES + mm                      # C x PLANES  (input channel index)
    cmask = (cc < C) & (mm < PLANES)
    tile = tl.load(base_addr + chan_idx * HW, mask=cmask, other=0.0)  # C x PLANES
    ssum = tl.sum(tile, 0) * invC                    # shape [NP2P]; ssum[m] = mean over c for offset m

    m_off = tl.arange(0, NP2P)
    pmask = m_off < PLANES
    out_row = hy * r + (m_off // r)
    out_col = hx * r + (m_off % r)
    out_off = n * (RH * RW) + out_row * RW + out_col
    tl.store(out_ptr + out_off, ssum, mask=pmask)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = int(upscale_factor)

    def forward(self, x):
        B, Cin, H, W = x.shape
        r = self.r
        C = Cin // (r * r)
        HW = H * W
        PLANES = r * r
        RH = H * r
        RW = W * r
        out = torch.empty((B, 1, RH, RW), device=x.device, dtype=x.dtype)
        NP2C = _np2(C)
        NP2P = _np2(PLANES)
        grid = (B, H, W)
        _ps_mean_kernel[grid](
            x, out,
            HW, W, C, r, PLANES, RH, RW, Cin * HW, 1.0 / C,
            NP2C, NP2P,
        )
        return out
