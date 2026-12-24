import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as tld


@triton.jit
def _fmod_roll_kernel(x_ptr, out_ptr, M, N, div_f, drow_s, scol_s,
                      BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mm = rm < M
    mn = rn < N
    mask = mm[:, None] & mn[None, :]

    # source coordinate rolling INTO (rm, rn): (rm - drow) mod M, (rn - scol) mod N
    # drow,scol in [0,M)/[0,N); single conditional wrap avoids negative-mod backend issues
    srow = rm - drow_s
    srow = tl.where(srow < 0, srow + M, srow)
    scolw = rn - scol_s
    scolw = tl.where(scolw < 0, scolw + N, scolw)

    sr2 = tl.broadcast_to(srow[:, None], (BM, BN))
    sc2 = tl.broadcast_to(scolw[None, :], (BM, BN))
    src_off = sr2 * N + sc2
    xv = tl.load(x_ptr + src_off, mask=mask, other=0.0)
    fmodv = tld.fmod(xv, div_f)
    dst_off = rm[:, None] * N + rn[None, :]
    tl.store(out_ptr + dst_off, fmodv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, shifts):
        super().__init__()
        self.divisor = divisor
        self.shifts = shifts

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        drow = int(self.shifts[0]) % M
        scol = int(self.shifts[1]) % N
        out = torch.empty_like(x)
        div_f = float(self.divisor)

        def _p2cap(v):
            p = 1
            while p * 2 <= v and p * 2 <= 32:
                p *= 2
            return p

        BM = _p2cap(M)
        BN = _p2cap(N)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fmod_roll_kernel[grid](x, out, M, N, div_f, drow, scol,
                                BM=BM, BN=BN)
        return out
