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

    # source coordinate rolling INTO (rm, rn): (rm - drow) wrap M, (rn - scol) wrap N.
    # drow in [0,M), scol in [0,N); rm-drow in (-M,M) so a single +M/+N conditional
    # wrap yields the correct non-negative residue (integer % on negatives is C-trunc
    # on this backend and must not be used).
    srow = rm - drow_s
    srow = tl.where(srow < 0, srow + M, srow)
    scolw = rn - scol_s
    scolw = tl.where(scolw < 0, scolw + N, scolw)

    sr2 = tl.broadcast_to(srow[:, None], (BM, BN))
    sc2 = tl.broadcast_to(scolw[None, :], (BM, BN))
    src_off = sr2 * N + sc2
    xv = tl.load(x_ptr + src_off, mask=mask, other=0.0)

    # IEEE fmod (truncation toward zero) for the positive runtime divisor div_f,
    # matching torch.fmod elementwise.
    quot = xv / div_f
    trunc_q = tl.floor(quot)
    trunc_q = tl.where(quot < 0, trunc_q + 1, trunc_q)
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

        # power-of-two tile edges from bit length (no Python loop / min wrapper)
        BM = 1 << (int(M) - 1).bit_length()
        BN = 1 << (int(N) - 1).bit_length()
        BM = 32 if BM > 32 else BM
        BN = 32 if BN > 32 else BN
        gm = (M + BM - 1) // BM
        gn = (N + BN - 1) // BN
        grid = (gm, gn)
        _fmod_roll_kernel[grid](x, out, M, N, div_f, drow, scol,
                                BM=BM, BN=BN)
        return out
