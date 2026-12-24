import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, M, N,
                               RP: tl.constexpr, BN: tl.constexpr):
    # Upper-triangular masked_select of x (M x N): emit, in row-major order, every
    # element x[i, j] with j >= i (reference: triu(ones_like(x))==1 -> masked_select).
    #
    # Program t owns a small 2D tile of rows [t*RP, (t+1)*RP) x cols [0, N).  Each row
    # i is compacted independently: within a row the kept elements are exactly columns
    # [i, N) in order, so row i emits its values contiguously into the global output.
    # Row i's global start (kept elements of all strictly-earlier rows) is closed form
    # base(i) = (i+1)*N//2 - i*(i+1)//2, so there is NO cross-program cursor and NO
    # atomic: every kept value goes to out[base(i) + (j - i)].  A single per-row
    # cumsum over length BN (<= N) provides the within-row rank; no 1D block is ever
    # larger than N, so the tile stays tiny and the NPU "ub overflow" (triggered by an
    # 8192-wide flat tile) cannot occur.  All index math is int32; only tl.load /
    # tl.store are used.
    pid = tl.program_id(0)
    r0 = pid * RP
    rr = tl.arange(0, RP)                       # [0, RP)
    cc = tl.arange(0, BN)                       # [0, BN), BN >= N
    i = r0 + rr                                 # global row index
    j = cc                                      # global col index

    keep = (j >= i[:, None]) & (j < N)          # [RP, BN]
    x_off = i[:, None] * N + j[None, :]         # [RP, BN]
    vals = tl.load(x_ptr + x_off, mask=keep, other=0.0)

    pref = tl.cumsum(keep.to(tl.int32), axis=1)             # inclusive rank in row
    base = ((i + 1) * N // 2) - (i * (i + 1) // 2)          # int32, per-row base
    dst = base[:, None] + (pref - 1)                        # [RP, BN]
    tl.store(out_ptr + dst, vals, mask=keep)


def _upper_count(M, N):
    # number of (i, j) with 0 <= i < M, 0 <= j < N, j >= i
    if N <= M:
        return M * (N + 1) // 2 - (M - N) * (M - N + 1) // 2
    return N * (N + 1) // 2 + (M - N) * N


def _next_pow2(v):
    p = 1
    while p < v:
        p = p << 1
    return p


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

        # small 2D tile: BN = pow2 >= N; RP = largest pow2 dividing M, kept in [1, 8].
        # For the reference (64, 128): RP = 8 -> tile [8, 128], 8 per-row cumsums of
        # length 128.  RP is always a divisor of M, so the last tile is full.
        BN = _next_pow2(N)
        RP = 1
        while (M % (RP * 2)) == 0 and RP < 8:
            RP *= 2
        if M < 8:
            RP = M
        RP = RP if (M % RP) == 0 else 1
        _triu_masked_select_kernel[(M // RP,)](
            x, out, M, N, RP=RP, BN=BN
        )
        return out


if __name__ == "__main__":
    def check(M, N):
        m = ModelNew()
        x = torch.randn(M, N)
        out = m(x)
        ref = torch.masked_select(x, torch.triu(torch.ones_like(x)) == 1)
        ok = (out.shape == ref.shape) and torch.equal(out, ref)
        print(M, N, "K=", ref.numel(), "ok=", ok)
        return ok

    for (M, N) in [(64, 128), (128, 64), (1, 1), (1, 7), (7, 1), (3, 3),
                   (5, 5), (4, 4), (64, 64), (100, 100), (65, 128), (128, 65),
                   (2, 3), (3, 2), (17, 17), (18, 18), (99, 100), (100, 99)]:
        assert check(M, N)
    print("ALL OK")
