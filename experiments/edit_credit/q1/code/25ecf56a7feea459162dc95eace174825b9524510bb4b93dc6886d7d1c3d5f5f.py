import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _padflip_kernel(X, OUT,
                    B, C, H, W, HP, WP,
                    CHTW, CHT, CW, CHTWP, CHTPW,
                    HW,
                    padval,
                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    inb = off < B * CHTPW

    # decode OUT flat index -> (b,c,i,j)  (power-of-2 divisors only)
    r = off - CHTWP
    r = tl.where(r >= 0, r, 0)
    r = r - CW
    r = tl.where(r >= 0, r, 0)
    r = r - CHT
    r = tl.where(r >= 0, r, 0)
    r = r - CHTW
    r = tl.where(r >= 0, r, 0)
    b = r // CHTPW
    b = tl.where(b >= B, B - 1, b)
    o = off - b * CHTPW
    c = o // CHTWP
    o = o - c * CHTWP
    i = o // WP
    jj = o - i * WP

    rb = B - 1 - b
    rc = C - 1 - c
    sx = i - 2
    sy = jj - 2
    valid = inb & (sx >= 0) & (sx < H) & (sy >= 0) & (sy < W)

    src = (rb * C + rc) * CHTW + sx * W + sy
    val = tl.load(X + src, mask=valid, other=0.0).to(tl.float32)
    val = tl.where(valid, val, padval)
    tl.store(OUT + off, val.to(X.dtype.element_ty), mask=inb)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = float(padding_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        HP = H + 4
        WP = W + 4
        out = torch.empty((B, C, HP, WP), device=x.device, dtype=x.dtype)
        HW = H * W
        CHTW = C * HW
        CHT = C * H
        CW = C * W
        CHTWP = HP * WP
        CHTPW = C * HP * WP
        XF = x.reshape(-1)
        OF = out.reshape(-1)
        BLOCK = 1024
        grid = (triton.cdiv(B * C * HP * WP, BLOCK),)
        _padflip_kernel[grid](
            XF, OF, B, C, H, W, HP, WP,
            CHTW, CHT, CW, CHTWP, CHTPW, HW,
            self.padding_value, BLOCK=BLOCK)
        return out
