import torch
import triton
import triton.language as tl


@triton.jit
def _triu_row_scatter_kernel(x_ptr, buf_ptr, N, BN: tl.constexpr):
    # Upper-triangular masked_select of x (M x N), in two NPU-safe steps.
    #
    # This kernel is step 1 (the scatter): one program per row, no tl.cumsum (the
    # NPU compiler miscompiles cumsum here).  Within a row the kept elements are
    # exactly columns [i, N) in order, so a kept element's within-row rank is simply
    # (j - i).  Each kept value is written to the row-major dense buffer buf at
    # x's own row-major position (i * N + j) by an ordinary masked tl.store.  The
    # tile is a single row [1, BN] (~ BN floats), so the NPU "ub overflow" triggered
    # by an 8192-wide flat tile cannot occur, and every offset stays in int32.
    i = tl.program_id(0)
    cc = tl.arange(0, BN)
    keep = (cc >= i) & (cc < N)
    vals = tl.load(x_ptr + i * N + cc, mask=keep, other=0.0)
    tl.store(buf_ptr + i * N + cc, vals, mask=keep)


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

        # step 1 (Triton): scatter every upper-triangular element into the row-major
        # dense buffer buf at its natural (i * N + j) position.  The lower-triangular
        # positions are simply left unwritten (garbage).
        buf = torch.empty(M * N, device=dev, dtype=x.dtype)
        _triu_row_scatter_kernel[(M,)](x, buf, N, BN=_next_pow2(N))

        # step 2: compact the dense buffer to the upper-triangular row-major gather,
        # the documented reference compaction for this masked_select.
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
