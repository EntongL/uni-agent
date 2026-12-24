import torch
import triton
import triton.language as tl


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

    # element rolling INTO (rm, rn): src = (rm - drow)%M, (rn - scol)%N
    src_row = (rm - drow_s) % M
    src_col = (rn - scol_s) % N
    sr2 = tl.broadcast_to(src_row[:, None], (BM, BN))
    sc2 = tl.broadcast_to(src_col[None, :], (BM, BN))
    src_off = sr2 * N + sc2
    xv = tl.load(x_ptr + src_off, mask=mask, other=0.0)
    # IEEE fmod (truncation toward zero) for positive divisor, matches torch.fmod
    quot = xv / div_f
    trunc_q = tl.where(quot < 0, tl.ceil(quot), tl.floor(quot))
    fmodv = xv - trunc_q * div_f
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
