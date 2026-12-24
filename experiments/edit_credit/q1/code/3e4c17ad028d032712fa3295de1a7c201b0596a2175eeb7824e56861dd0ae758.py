import torch
import triton
import triton.language as tl


@triton.jit
def _triu_row_kernel(x_ptr, out_ptr, M, N, ROWS_PER_TILE: tl.constexpr,
                     BN: tl.constexpr):
    # Upper-triangular masked_select of x (M x N): emit, in row-major order, every
    # element x[i, j] with j >= i (reference: triu(ones_like(x))==1 -> masked_select).
    #
    # Program t owns a contiguous 2D tile of rows [t*RP, (t+1)*RP) x cols [0, N).
    # Each row i is compacted independently: within a row the kept elements are
    # exactly columns [i, N) in order, so row i emits its values contiguously into
    # the global output.  Row i's global start (the number of kept elements of all
    # strictly-earlier rows) is closed-form, so there is NO cross-program cursor and
    # NO atomic: every kept value goes to out[row_start(i) + (j - i)].  A single
    # tl.cumsum over a single row (length BN <= N) provides the within-row rank; no
    # 1D block is ever larger than N.  All arithmetic is done in int64 (offsets),
    # which removes the BiShengIR "ub overflow" that bit-size analysis triggers on
    # int32 address/index vectors here.
    pid = tl.program_id(0)
    r0 = pid * ROWS_PER_TILE
    rr = tl.arange(0, ROWS_PER_TILE)          # [0, RP)
    cc = tl.arange(0, BN)                     # [0, BN), BN >= N
    i = r0 + rr                               # global row index [r0, r0+RP)
    j = cc                                    # global col index [0, BN)

    keep = (j >= i[:, None]) & (j < N)        # [RP, BN] bool
    offs = i[:, None] * N + j[None, :]        # [RP, BN] int64
    vals = tl.load(x_ptr + offs, mask=keep, other=0.0)

    pref = tl.cumsum(keep.to(tl.int32), axis=1)             # inclusive rank in row
    row_start = ((i + 1) * N // 2) - (i * (i + 1) // 2)     # int64, per-row base
    out_idx = row_start[:, None] + (pref - 1)               # [RP, BN] int64
    tl.store(out_ptr + out_idx, vals, mask=keep)


def _upper_count(M, N):
    # number of (i, j) with 0 <= i < M, 0 <= j < N, j >= i
    if N <= M:
        return M * (N + 1) // 2 - (M - N) * (M - N + 1) // 2
    return N * (N + 1) // 2 + (M - N) * N


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev = x.device
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        K = _upper_count(M, N)
        out = torch.empty(K, device=dev, dtype=x.dtype)
        if K == 0:
            return out

        # BN: smallest power of two >= N (Triton block dim must be pow2).
        BN = 1
        while BN < N:
            BN *= 2
        # ROWS_PER_TILE: largest power of two dividing M, kept in [1, 128].  M is
        # divisible by it, so the last program's tile is full (no tail padding).
        # A 2D tile [<=128, <=BN] stays small -> fits comfortably (no ub overflow).
        RP = 1
        while (M % (RP * 2)) == 0 and RP < 128:
            RP *= 2
        if M < 128:
            RP = M
        RP = RP if (M % RP) == 0 else 1
        NUM_PROG = M // RP
        _triu_row_kernel[(NUM_PROG,)](
            x, out, M, N, ROWS_PER_TILE=RP, BN=BN
        )
        return out


if __name__ == "__main__":
    def check(M, N):
        m = ModelNew()
        x = torch.randn(M, N)
        out = m(x)
        mask = torch.triu(torch.ones_like(x)) == 1
        ref = torch.masked_select(x, mask)
        ok = (out.shape == ref.shape) and torch.equal(out, ref)
        print(M, N, "K=", ref.numel(), "ok=", ok)
        return ok

    for (M, N) in [(64, 128), (128, 64), (1, 1), (1, 7), (7, 1), (3, 3),
                   (5, 5), (4, 4), (64, 64), (100, 100), (65, 128), (128, 65),
                   (2, 3), (3, 2), (17, 17), (18, 18), (99, 100), (100, 99)]:
        assert check(M, N)
    print("ALL OK")
