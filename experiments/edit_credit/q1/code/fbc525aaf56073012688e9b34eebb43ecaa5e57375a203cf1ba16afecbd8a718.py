import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_roll_fused_kernel(X, Out, DIVISOR, R, C,
                            S0, S1,
                            BLOCK_SIZE: tl.constexpr):
    # x_out[r, c] = fmod( x_in[(r - S0) mod R, (c - S1) mod C], DIVISOR )
    # For shifts=(1,-1): S0=1, S1=-1 -> src_r=(r-1)%R, src_c=(c+1)%C
    offs_r = tl.program_id(0).to(tl.int32)
    srow = ((offs_r - S0) % R + R) % R  # scalar src row, non-negative
    cb = tl.cdiv(C, BLOCK_SIZE)
    for cbid in tl.range(0, cb):
        colbase = cbid * BLOCK_SIZE
        ar = tl.arange(0, BLOCK_SIZE)
        offs_c = colbase + ar
        mask = offs_c < C
        # elementwise non-negative column wrap of source index
        src_c = ((colbase + ar - S1) % C + C) % C
        xp = X + srow * C + src_c
        val = tl.load(xp, mask=mask)
        # C-style fmod (truncating): fmod(a, b) = a - b * trunc(a / b)
        # trunc toward zero via floor/ceil selection keeps float range safe
        qf = val / DIVISOR
        pos = qf >= 0.0
        trunc_q = tl.where(pos, tl.floor(qf), tl.ceil(qf))
        res = val - DIVISOR * trunc_q
        out_off = offs_r * C + offs_c
        tl.store(Out + out_off, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = divisor
        self.shifts = shifts

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape[0], x.shape[1]
        out = torch.empty_like(x)
        S0 = int(self.shifts[0])
        S1 = int(self.shifts[1])
        DIVISOR = float(self.divisor)

        BLOCK_SIZE = 32
        grid = (R,)
        _fmod_roll_fused_kernel[grid](x, out, DIVISOR, R, C, S0, S1,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return out
