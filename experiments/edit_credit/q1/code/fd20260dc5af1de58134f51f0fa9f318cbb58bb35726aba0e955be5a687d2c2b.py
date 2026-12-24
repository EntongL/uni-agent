import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_roll_kernel(
    Xp, Op,
    M, N,
    divisor,
    s0, s1,
    TILE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * TILE + tl.arange(0, TILE)
    rn = pid_n * TILE + tl.arange(0, TILE)

    mask = (rm[:, None] < M) & (rn[None, :] < N)

    # source index after inverse roll: out[i,j] = F[(i-s0)%M, (j-s1)%N]
    src_i = (rm - s0) % M
    src_j = (rn - s1) % N

    x = tl.load(Xp + src_i[:, None] * N + src_j[None, :], mask=mask)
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
        out = torch.empty_like(x)

        d = self.divisor
        if torch.is_tensor(d):
            dval = float(d.item())
        else:
            dval = float(d)

        TILE = 16
        grid = (triton.cdiv(M, TILE), triton.cdiv(N, TILE))
        _fmod_roll_kernel[grid](
            x, out, M, N, dval, s0, s1, TILE=TILE,
        )
        return out
