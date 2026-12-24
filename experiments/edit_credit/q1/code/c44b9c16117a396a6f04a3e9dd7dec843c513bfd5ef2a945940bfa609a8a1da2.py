import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _padflip_kernel(X, OUT,
                    B, C, H, W, HP, WP,
                    PB, PC, PH, PW,
                    BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    ti = tl.program_id(2)
    tj = tl.program_id(3)

    offs_i = ti * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = tj * BLOCK_J + tl.arange(0, BLOCK_J)

    # reversed batch / channel
    rb = B - 1 - b
    rc = C - 1 - c

    # reversed output height / width -> padded index
    pi = (HP - 1) - offs_i
    pj = (WP - 1) - offs_j

    # padded -> input source index
    sx = pi - PB
    sy = pj - PW

    inb = (sx >= 0) & (sx < H)
    inc = (sy >= 0) & (sy < W)
    valid = inb & inc

    src_x = rb * (C * H * W) + rc * (H * W)
    row_off = sx * W + sy
    Xbase = tl.load(X + src_x + row_off, mask=valid, other=0.0)

    tl.store(OUT + (b * (C * HP * WP) + c * (HP * WP) + offs_i * WP + offs_j),
             Xbase, mask=(offs_i < HP) & (offs_j < WP))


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

        BLOCK_I = 32
        BLOCK_J = 64
        grid = (B, C, triton.cdiv(HP, BLOCK_I), triton.cdiv(WP, BLOCK_J))
        _padflip_kernel[grid](
            x, out,
            B, C, H, W, HP, WP,
            PB, PC, PT, PL,
            BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J,
        )
        return out
