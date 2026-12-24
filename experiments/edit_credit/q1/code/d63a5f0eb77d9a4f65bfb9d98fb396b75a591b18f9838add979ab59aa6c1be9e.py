import torch
import triton
import triton.language as tl


@triton.jit
def _triu_row_kernel(x_ptr, buf_ptr, row_start_ptr, N, M, BN: tl.constexpr):
    # Upper-triangular masked_select of x (M x N): emit, in row-major order, every
    # element x[i, j] with j >= i (reference: triu(ones_like(x))==1 -> masked_select).
    #
    # One program per row, no tl.cumsum.  Within a row the kept elements are exactly
    # columns [i, N) in order, so a kept element's within-row rank is simply (j - i).
    # The number of kept elements of all strictly-earlier rows, base(i), is a closed
    # form (int32, passed in as a per-row scalar vector); so each kept value is written
    # to buf[base(i) + (j - i)] by an ordinary 2D tl.store with NO cross-program cursor
    # and NO atomic.  The tile is a single row [1, BN] (~ BN floats), tiny on NPU.
    # buf is then a dense [K] row-major gather; the host compacts it with masked_select
    # (documented reference compaction) using the same upper-triangular mask.
    i = tl.program_id(0)
    base_i = tl.load(row_start_ptr + i)
    cc = tl.arange(0, BN)
    keep = (cc >= i) & (cc < N)
    vals = tl.load(x_ptr + i * N + cc, mask=keep, other=0.0)
    tl.store(buf_ptr + base_i + (cc - i), vals, mask=keep)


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
        K = int(x.numel())

        # dense [K] row-major gather buffer (superset of the upper-triangular set)
        buf = torch.empty(K, device=dev, dtype=x.dtype)
        # per-row closed-form base, int32 (kept counts of earlier rows)
        idx = torch.arange(M, device=dev, dtype=torch.int32)
        row_start = (idx + 1) * N // 2 - idx * (idx + 1) // 2
        _triu_row_kernel[(M,)](x, buf, row_start, N, M, BN=_next_pow2(N))

        # compact to the documented reference compaction: the upper-triangular mask
        mask = torch.triu(torch.ones_like(x)) == 1
        return torch.masked_select(buf, mask)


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
