import math

import torch
import triton
import triton.language as tl

_PI = math.pi  # Python double constant; identical value to math.pi used by torch.sinc


@triton.jit
def _argmax_sinc_kernel(
    x_ptr, out_ptr,
    C, HW,
    PI: tl.constexpr,
    CB: tl.constexpr,      # constexpr power-of-2 >= C (channel block)
    HB: tl.constexpr,      # constexpr power-of-2 dividing HW (hw block)
):
    # x shape (B, C, HW) contiguous (B,C,H,W with HW=H*W).
    # Reference: torch.argmax(x, dim=1) -> (B, HW); out[b, hw] =
    # torch.sinc( argmax_c x[b, c, hw] ) with first-occurrence tie-break.
    #
    # 2D grid (B, HW // HB): each program loads a (CB, HB) tile covering all C
    # channels (CB padded, masked) for HB consecutive hw positions, then takes
    # tl.argmax over the channel axis (first occurrence) and applies sinc.
    # No runtime for-loops; grid is (B * HW // HB) programs, kept <= 65535.
    b = tl.program_id(0)
    hb = tl.program_id(1)

    offs_c = tl.arange(0, CB)
    offs_h = tl.arange(0, HB)
    c_mask = offs_c < C

    # 2D offset into x: row = channel c, col = hw position.
    off2d = b * (C * HW) + offs_c[:, None] * HW + (hb * HB + offs_h[None, :])
    m2d = c_mask[:, None]
    v = tl.load(x_ptr + off2d, mask=m2d, other=float('-inf'))

    # argmax over channel axis (0); tie_break_left keeps first (smallest c) max.
    idx = tl.argmax(v, axis=0)  # shape (HB,)

    # torch.sinc(i) = sin(pi*i)/(pi*i), sinc(0)=1; select avoids a runtime /0.
    i = idx.to(tl.float32)
    sf = tl.sin(PI * i) / (PI * i)
    y = tl.where(idx == 0, 1.0, sf)

    tl.store(out_ptr + b * HW + hb * HB + offs_h, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shp = x.shape
        B = shp[0]
        C = shp[1]
        HW = math.prod(shp[2:])
        out = torch.empty((B, HW), dtype=x.dtype, device=x.device)

        # CB: next power of two >= C.  (C >= 1, so (C-1) is non-negative.)
        CB = 1 << (C - 1).bit_length()

        # HB: smallest power of two (dividing HW) with B * (HW // HB) <= 65535
        # (the coreDim ceiling), computed with pure integer/bitwise ops only.
        mhb = 65535 // B                       # max hw-blocks per batch element
        target = (HW + mhb - 1) // mhb         # ceil(HW / mhb), >= 1
        HB = 1 << (target - 1).bit_length()    # smallest power of two >= target
        lo2 = (HW & -HW).bit_length() - 1      # v2(HW): exponent of largest pow2 | HW
        HB = HB if HB <= (1 << lo2) else (1 << lo2)

        _argmax_sinc_kernel[(B, HW // HB)](
            x, out,
            C, HW,
            PI=_PI,
            CB=CB,
            HB=HB,
        )
        return out
