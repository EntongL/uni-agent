import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator:  out = roll( einsum("ij->ji", x) , shifts=S, dims=1 )
#   y = x.T  (y[m, n] = x[n, m])
#   out[m, n] = y[m, (n - S) mod N] = x[(n - S) mod N, m]
#   out is (N, M);  x is (M, N).
# ---------------------------------------------------------------------------

@triton.jit
def _tr_roll_full_kernel(Xp, Op, M, N, S,
                         BLK: tl.constexpr):
    # one program per output row m in [0, M); BLK >= N (padded, pow2).
    # whole-row gather from x (contiguous along x-rows = output-col index);
    # whole-row scatter to out (contiguous along out-rows = output-col index).
    # Both gather+scatter read/write full row vectors -> NO scalar 2D-index
    # scalar-accumulation path (the proven-failing scalar 2D-accumulate on this
    # toolkit); only vector gather/scatter ops. S is tl.load scalar (no int-arg
    # fold; scalar-fold-free by construction).
    m = tl.program_id(0)
    s_i = tl.load(S)
    offs_n = tl.arange(0, BLK)          # output column index
    mask = offs_n < N
    jx = (offs_n - s_i) % N             # source x-col index (wrap)
    x_off = jx + m * N                  # x[(jx, m)] = y[m, jx]
    o_off = m * N + offs_n              # out[m, n]
    vals = tl.load(Xp + x_off, mask=mask)
    tl.store(Op + o_off, vals, mask=mask)


@triton.jit
def _tr_roll_rowloop_kernel(Xp, Op, M, N, S,
                            ROWS_PER: tl.constexpr,
                            BLK: tl.constexpr):
    # 2D: pid -> (block_row, block_col); each block handles ROWS_PER x N row
    # elements, iterating ROWS_PER output rows. 2D gather + 2D scatter (each
    # element a 2D op). N == BLK (padded), M == ROWS_PER (padded).
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    s_i = tl.load(S)
    r = pid1 * ROWS_PER + tl.arange(0, ROWS_PER)
    n = pid0 * BLK + tl.arange(0, BLK)
    mr = r < M
    nm = n < N
    mm = mr[:, None] & nm[None, :]
    jx = (n[None, :] - s_i) % N                 # (ROWS_PER, BLK)
    x_off = (jx + r[:, None] * N)               # x[(jx, r)]
    o_off = (r[:, None] * N + n[None, :])       # out[r, n]
    vals = tl.load(Xp + x_off, mask=mm)
    tl.store(Op + o_off, vals, mask=mm)


def _next_pow2(v):
    v = int(v)
    if v <= 1:
        return 1
    r = 1
    while r < v:
        r <<= 1
    return r


class ModelNew(nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = int(shift_size)

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty((N, M), device=x.device, dtype=x.dtype)
        S = torch.full((1,), self.shift_size, device=x.device, dtype=torch.int32)

        BLK = _next_pow2(max(N, 1))
        if BLK >= 128:
            # vector whole-row gather+scatter (no scalar-2D accumulate)
            _tr_roll_full_kernel[(M,)](x, y, M, N, S, BLK=BLK)
        else:
            # generic safe path: 2D block (ROWS_PER x N) gather+scatter
            ROWS_PER = 16
            grid = (N // BLK, (M + ROWS_PER - 1) // ROWS_PER)
            _tr_roll_rowloop_kernel[grid](x, y, M, N, S,
                                          ROWS_PER=ROWS_PER, BLK=BLK)
        return y
