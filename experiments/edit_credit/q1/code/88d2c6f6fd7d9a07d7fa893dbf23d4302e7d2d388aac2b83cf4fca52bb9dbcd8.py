import torch
import triton
import triton.language as tl


@triton.jit
def _triu_row_kernel(x_ptr, out_ptr, N, row_start, BN: tl.constexpr):
    # Upper-triangular masked_select of x (M x N): emit, in row-major order, every
    # element x[i, j] with j >= i (reference: triu(ones_like(x))==1 -> masked_select).
    #
    # One program per row.  Row i's kept elements are exactly columns [i, N) in
    # order, so within a row they are contiguous in row-major order and the within-row
    # rank of a kept element is simply (j - i) -- no tl.cumsum anywhere.  The number
    # of kept elements of all strictly-earlier rows is a closed-form scalar
    # row_start(i) computed host-side (int64), passed as an argument.  So every kept
    # value is written to out[row_start + (j - i)] by an ordinary 2D tl.store: no
    # cross-program cursor, no atomic, and no 1D block larger than N (BN).  The tile
    # is a single row [1, BN] (~ BN floats), comfortably inside NPU local-memory.
    i = tl.program_id(0)
    cc = tl.arange(0, BN)
    keep = (cc >= i) & (cc < N)
    vals = tl.load(x_ptr + i * N + cc, mask=keep, other=0.0)
    tl.store(out_ptr + row_start + (cc - i), vals, mask=keep)


def _row_starts(M, N):
    # host-side int64 base offset for each row i = # kept elements of rows < i
    idx = torch.arange(M, dtype=torch.int64)
    s = (idx + 1) * N // 2 - idx * (idx + 1) // 2
    return s, int(s[M - 1].item())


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
        row_start, K = _row_starts(M, N)
        out = torch.empty(K, device=dev, dtype=x.dtype)
        if K == 0:
            return out
        BN = _next_pow2(N)
        _triu_row_kernel[(M,)](x, out, N, row_start, BN=BN)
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
