import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(
    x_ptr, out_ptr,
    L,
    N,
    ROWS_PER_PROG: tl.constexpr,
):
    # x: (N, L) float32. y = mish(x); out = avg_pool1d(y, kernel_size=2, stride=2).
    # Output shape (N, L // 2). Each output element is the mean of a contiguous
    # pair of mish values: out[n, j] = (mish(x[n, 2j]) + mish(x[n, 2j+1])) / 2.
    # Grid is (ROWS_PER_PROG, L//2); program (r, j) handles row r, r+ROWS_PER_PROG, ...
    r = tl.program_id(0)
    j = tl.program_id(1)
    half = L // 2

    row = r
    while row < N:
        base = x_ptr + row * L
        v0 = tl.load(base + 2 * j)
        v1 = tl.load(base + 2 * j + 1)

        m0 = v0 * tl.sigmoid(v0)
        m1 = v1 * tl.sigmoid(v1)

        out = (m0 + m1) * 0.5
        tl.store(out_ptr + row * half + j, out)
        row += ROWS_PER_PROG


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, L = x.shape
        half = L // 2
        out = torch.empty((N, half), dtype=x.dtype, device=x.device)
        ROWS_PER_PROG = 2  # grid (2, L//2) -> (2, 512) = 1024 programs
        _mish_avgpool1d_kernel[(ROWS_PER_PROG, half)](x, out, L, N, ROWS_PER_PROG=ROWS_PER_PROG)
        return out
