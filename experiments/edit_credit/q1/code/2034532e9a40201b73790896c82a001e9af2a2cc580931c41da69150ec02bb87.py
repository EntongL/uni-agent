import torch
import triton
import triton.language as tl


@triton.jit
def _sort_rows_transpose_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr, LOG2_N: tl.constexpr, P: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    ptr = X + pid * N + offs
    x = tl.load(ptr, mask=mask, other=float("inf"))

    # In-register bitonic sort (Battaglia network).
    # P[e] = 2**e (precomputed constexpr list). After the full sequence,
    # x is sorted ascending in the register tile.
    for s in range(1, LOG2_N + 1):
        for k in range(s, 0, -1):
            for j in range(1, P[s - k]):
                j = j.to(tl.int32)
                i1 = offs & (P[j + k - 1] - 1)
                i2 = i1 + P[k - 1]
                is1 = (i1 & P[k - 1]) == 0
                is2 = is1 ^ True
                x1 = tl.where(is1, x, 0.0)
                x2 = tl.where(is2, x, 0.0)
                min12 = tl.minimum(x1, x2)
                max12 = tl.maximum(x1, x2)
                if j == 1:
                    x = tl.where(i1 < i2, min12, max12)
                else:
                    x = min12 + max12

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
        P = [1 << e for e in range(LOG2_N + 4)]
        _sort_rows_transpose_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE, LOG2_N=LOG2_N, P=P)
        return out
