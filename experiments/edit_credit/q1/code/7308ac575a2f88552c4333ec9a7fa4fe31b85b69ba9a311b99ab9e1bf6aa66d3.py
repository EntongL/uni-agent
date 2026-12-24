import torch
import triton
import triton.language as tl


@triton.jit
def _fm_floormod(a, m):
    r = a % m
    return tl.where(r < 0, r + m, r)


@triton.jit
def _fmod_roll_fwd(Xp, Op, M, N, s0, s1, df,
                   BM: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mm = rm < M
    mn = rn < N
    keep = mm[:, None] & mn[None, :]

    gm = _fm_floormod(rm - s0, M)
    gn = _fm_floormod(rn - s1, N)

    sp = Xp + gm[:, None] * N + gn[None, :]
    v = tl.load(sp, mask=keep, other=0.0)

    q = v / df
    tq = tl.where(q >= 0, tl.floor(q), tl.ceil(q))
    fv = v - tq * df

    dp = Op + rm[:, None] * N + rn[None, :]
    tl.store(dp, fv, mask=keep)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = divisor
        self.shifts = shifts

    def forward(self, x):
        xc = x.contiguous()
        shape = xc.shape
        nd = xc.dim()
        if nd == 2:
            M = shape[0]
            N = shape[1]
            xb = xc
        else:
            M = shape[0]
            N = xc.numel() // M
            xb = xc.view(M, N)

        if M <= 128:
            BM = triton.next_power_of_2(M)
        else:
            BM = 128
        if N <= 128:
            BN = triton.next_power_of_2(N)
        else:
            BN = 128

        gm = triton.cdiv(M, BM)
        gn = triton.cdiv(N, BN)
        grid = (gm, gn)

        ob = torch.empty_like(xb)
        df = float(self.divisor)
        sh0 = int(self.shifts[0])
        sh1 = int(self.shifts[1])
        _fmod_roll_fwd[grid](xb, ob, M, N, sh0, sh1, df, BM=BM, BN=BN)

        if nd == 2:
            return ob
        return ob.view(shape)
