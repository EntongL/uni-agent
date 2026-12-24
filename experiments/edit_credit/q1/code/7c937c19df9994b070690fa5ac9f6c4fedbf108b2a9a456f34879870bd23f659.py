import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, row_start_ptr, N, BN: tl.constexpr):
    # Upper-triangular masked_select of x (M x N): emit, in row-major order, every
    # element x[i, j] with j >= i (reference: triu(ones_like(x))==1 -> masked_select).
    #
    # One program per row, no tl.cumsum (the NPU compiler miscompiles cumsum here).
    # Within a row the kept elements are exactly columns [i, N) in order, so a kept
    # element's within-row rank is simply (j - i).  The number of kept elements of all
    # strictly-earlier rows, base(i) = (i+1)*N//2 - i*(i+1)//2, is a closed-form int32
    # scalar loaded from row_start_ptr.  Every kept value is therefore written by one
    # ordinary masked tl.store to out[base(i) + (j - i)]: NO cross-program cursor, NO
    # atomic.  The tile is a single row [1, BN] (~ BN floats), small enough that the
    # NPU "ub overflow" (which hit an 8192-wide flat tile) cannot occur; all index math
    # is int32.  out has the closed-form element count _upper_count(M, N).
    i = tl.program_id(0)
    base_i = tl.load(row_start_ptr + i)         # int32 scalar
    cc = tl.arange(0, BN)
    keep = (cc >= i) & (cc < N)
    vals = tl.load(x_ptr + i * N + cc, mask=keep, other=0.0)
    tl.store(out_ptr + base_i + (cc - i), vals, mask=keep)


def _next_pow2(v):
    p = 1
    while p < v:
        p = p << 1
    return p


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
        # per-row closed-form base, int32 (kept counts of strictly-earlier rows)
        idx = torch.arange(M, device=dev, dtype=torch.int32)
        row_start = (idx + 1) * N // 2 - idx * (idx + 1) // 2
        _triu_masked_select_kernel[(M,)](x, out, row_start, N, BN=_next_pow2(N))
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
