import torch
import triton
import triton.language as tl


@triton.jit
def _sort_rows_transpose_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr, LOG2_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    ptr = X + pid * N + offs
    x = tl.load(ptr, mask=mask, other=float("inf"))

    # In-register bitonic sort (Battaglia network).
    # For exponent e = s - k the number of j-iterations is 2**e. Since e is a
    # Python int at compile time, 2**e is a Python int and range(1, 2**e) is a
    # valid compile-time range (no constexpr subscripting). After the full
    # sequence x is sorted ascending in the register tile.
    for s in range(1, LOG2_N + 1):
        for k in range(s, 0, -1):
            e = s - k
            for j in range(1, 2 ** e):
                i1 = offs & (2 ** (j + k - 1) - 1)
                i2 = i1 + 2 ** (k - 1)
                is1 = (i1 & 2 ** (k - 1)) == 0
                is2 = ~is1
                x1 = tl.where(is1, x, float("inf"))
                x2 = tl.where(is2, x, float("inf"))
                min12 = tl.minimum(x1, x2)
                max12 = tl.maximum(x1, x2)
                x = min12 + tl.where(i1 < i2, 0.0, max12)

    # Transpose store: output shape [N, M], out[j, pid] = x[j]
    yptr = Y + offs * M + pid
    tl.store(yptr, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((N, M), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        LOG2_N = BLOCK_SIZE.bit_length() - 1
        _sort_rows_transpose_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE, LOG2_N=LOG2_N)
        return out
