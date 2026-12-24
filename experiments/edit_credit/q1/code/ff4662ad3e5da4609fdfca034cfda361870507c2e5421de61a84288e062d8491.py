import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_roll_fused(
    X, Y,
    R, C,
    div,
    s0, s1,
    BLOCK_SIZE: tl.constexpr,
):
    # Single fused pass over the (R, C) destination grid.
    #   torch reference:
    #       y = fmod(x, div)              # elementwise, C-fmod (trunc toward 0)
    #       out = roll(y, shifts=(s0,s1), dims=(0,1))
    #   roll gather form:
    #       out[i, j] = y[(i - s0) mod R, (j - s1) mod C]   (floored modulo)
    # So per destination cell we gather the source cell from X, fmod it, store.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = R * C
    mask = offs < total

    i = offs // C
    j = offs % C

    # floored modulo flmod(a, m) = a - m * floor(a / m)  (m > 0)
    ai = i - s0
    aj = j - s1
    fi = tl.floor(ai.to(tl.float32) / R.to(tl.float32))
    fj = tl.floor(aj.to(tl.float32) / C.to(tl.float32))
    si = ai - fi.to(ai.dtype) * R
    sj = aj - fj.to(aj.dtype) * C

    slin = si * C + sj
    xv = tl.load(X + slin, mask=mask)

    # C fmod: a - m * trunc(a/m); trunc toward zero == floor(z>=0) else ceil(z<0)
    q = xv / div
    tq = tl.where(q >= 0.0, tl.floor(q), tl.ceil(q))
    res = xv - div * tq

    tl.store(Y + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = divisor
        self.shifts = shifts

    def forward(self, x):
        x = x.contiguous()
        R = int(x.shape[0])
        C = int(x.shape[1])
        numel = R * C

        y = torch.empty((R, C), dtype=x.dtype, device=x.device)

        BLOCK = 128
        grid = (triton.cdiv(numel, BLOCK),)
        _fmod_roll_fused[grid](
            x, y, R, C,
            self.divisor,
            int(self.shifts[0]), int(self.shifts[1]),
            BLOCK_SIZE=BLOCK,
        )
        return y
