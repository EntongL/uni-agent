import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_roll_kernel(X, OUT, R, C, s0, s1, divv,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = R * C
    mask = offs < total
    # output (row, col) from linear index
    r = offs // C
    c = offs % C
    # source index after roll: out[r,c] = fm[(r-s0) mod R][(c-s1) mod C]
    src_r = ((r - s0) % R + R) % R
    src_c = ((c - s1) % C + C) % C
    src_lin = src_r * C + src_c
    xv = tl.load(X + src_lin, mask=mask, other=0.0)
    # C/PyTorch fmod: x - d * trunc(x / d), trunc toward zero.
    # divv may be an int scalar; promotion to xv dtype happens in the division.
    ratio = xv / divv
    tr = tl.where(ratio >= 0, tl.floor(ratio), tl.ceil(ratio))
    fv = xv - divv * tr
    tl.store(OUT + offs, fv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = divisor
        self.shifts = shifts

    def forward(self, x):
        x = x.contiguous()
        R = x.shape[0]
        C = x.shape[1]
        out = torch.empty_like(x)
        total = R * C
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        s0 = self.shifts[0]
        s1 = self.shifts[1]
        divv = self.divisor
        _fmod_roll_kernel[grid](x, out, R, C, s0, s1, divv,
                                BLOCK_SIZE=BLOCK_SIZE)
        return out
