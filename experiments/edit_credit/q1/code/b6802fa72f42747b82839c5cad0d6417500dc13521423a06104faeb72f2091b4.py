import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_roll_kernel(
    Xp, Op,
    M, N,
    divisor,
    s0r, s1r,
    TILE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * TILE + tl.arange(0, TILE)
    rn = pid_n * TILE + tl.arange(0, TILE)

    mask = (rm[:, None] < M) & (rn[None, :] < N)

    # s0r in [0,M), s1r in [0,N). out[i,j] = F[(i-s0)%M, (j-s1)%N] (floor mod).
    # rm - s0r in (-(M-1), M-1); one conditional +M yields floor-mod result.
    si = rm - s0r
    si = tl.where(si < 0, si + M, si)
    sj = rn - s1r
    sj = tl.where(sj < 0, sj + N, sj)

    x = tl.load(Xp + si[:, None] * N + sj[None, :], mask=mask)
    # fmod(x, d) = x - d * trunc(x / d); trunc toward zero (torch.fmod semantics)
    q = x / divisor
    trunc_q = tl.where(q >= 0.0, tl.floor(q), tl.ceil(q))
    xf = x - trunc_q * divisor
    tl.store(Op + rm[:, None] * N + rn[None, :], xf, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = divisor
        self.shifts = shifts

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        s0 = int(self.shifts[0])
        s1 = int(self.shifts[1])
        s0r = s0 % M
        s1r = s1 % N
        out = torch.empty_like(x)

        dv = self.divisor
        if type(dv) is int or type(dv) is float:
            dval = float(dv)
        else:
            dval = float(dv.detach().item())

        TILE = 16
        grid = (triton.cdiv(M, TILE), triton.cdiv(N, TILE))
        _fmod_roll_kernel[grid](
            x, out, M, N, dval, s0r, s1r, TILE=TILE,
        )
        return out
