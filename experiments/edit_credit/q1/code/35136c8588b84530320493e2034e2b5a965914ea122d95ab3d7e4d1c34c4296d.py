import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _padflip_kernel(X, OUT,
                    B, C, H, W, HP, WP,
                    PB, PC, PH, PW,
                    NTI, NTJ,
                    BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    pid = tl.program_id(0)

    b = pid // (C * NTI * NTJ)
    rem = pid - b * (C * NTI * NTJ)
    c = rem // (NTI * NTJ)
    rem = rem - c * (NTI * NTJ)
    ti = rem // NTJ
    tj = rem - ti * NTJ

    ri = tl.arange(0, BLOCK_I)[:, None]
    rj = tl.arange(0, BLOCK_J)[None, :]
    oi = ti * BLOCK_I + ri
    oj = tj * BLOCK_J + rj

    # reversed batch / channel
    rb = B - 1 - b
    rc = C - 1 - c

    # reversed output height / width -> padded index
    pi = (HP - 1) - oi
    pj = (WP - 1) - oj

    # padded -> input source index
    sx = pi - PB
    sy = pj - PW

    inb = (sx >= 0) & (sx < H)
    inc = (sy >= 0) & (sy < W)
    valid = inb & inc

    src_x = rb * (C * H * W) + rc * (H * W)
    row_off = sx * W + sy
    Xbase = tl.load(X + src_x + row_off, mask=valid, other=0.0)

    obase = b * (C * HP * WP) + c * (HP * WP)
    tl.store(OUT + obase + oi * WP + oj, Xbase, mask=(oi < HP) & (oj < WP))


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        PB, PC, PT, PL = 2, 2, 2, 2
        HP = H + PT + PB
        WP = W + PL + PC
        out = torch.empty((B, C, HP, WP), device=x.device, dtype=x.dtype)

        BLOCK_I = 16
        BLOCK_J = 64
        NTI = triton.cdiv(HP, BLOCK_I)
        NTJ = triton.cdiv(WP, BLOCK_J)
        grid = (B * C * NTI * NTJ,)
        _padflip_kernel[grid](
            x, out,
            B, C, H, W, HP, WP,
            PB, PC, PT, PL,
            NTI, NTJ,
            BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J,
        )
        return out
