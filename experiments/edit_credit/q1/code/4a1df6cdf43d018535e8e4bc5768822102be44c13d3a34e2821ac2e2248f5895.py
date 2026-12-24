import torch
import triton
import triton.language as tl


@triton.jit
def _sort_rows_transpose_kernel(X, Y, M, N,
                                BLOCK_SIZE: tl.constexpr,
                                LOG2_N: tl.constexpr,
                                HALF: tl.constexpr,
                                JCOUNT: tl.constexpr,
                                MASKS: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    ptr = X + pid * N + offs
    x = tl.load(ptr, mask=mask, other=float("inf"))

    # In-register bitonic sort (Battaglia network).
    # A tl.constexpr is not a Python int, so 2 ** e and JCOUNT[e] both fail.
    # Instead every power-of-two (HALF[k] = 2**(k-1)) and the j-count
    # (JCOUNT[e] = 2**e) is precomputed in forward as a plain Python int, and
    # the (i1 < i2) comparison is precomputed as a Python-int bitmask
    # (MASKS[k]). Indexing a constexpr list by a Python int works at compile
    # time. e = s - k; j iterates 1 .. 2**e. After the full sequence x is
    # sorted ascending in the register tile.
    for s in range(1, LOG2_N + 1):
        for k in range(s, 0, -1):
            e = s - k
            half = HALF[k]
            for j in range(1, JCOUNT[e]):
                jj = j.to(tl.int32)
                base = tl.exp2(jj + k - 1, dtype=tl.float32).to(tl.int32)
                i1 = offs & (base - 1)
                i2 = i1 + half
                is1 = (i1 & half) == 0
                is2 = ~is1
                x1 = tl.where(is1, x, float("inf"))
                x2 = tl.where(is2, x, float("inf"))
                min12 = tl.minimum(x1, x2)
                max12 = tl.maximum(x1, x2)
                sel = tl.where(offs & MASKS[k] != 0, 0.0, max12)
                x = min12 + sel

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
        # Precompute all powers-of-two and the i1<i2 masks as Python ints so
        # the kernel never performs constexpr arithmetic or subscripting.
        HALF = [0] + [1 << (k - 1) for k in range(1, LOG2_N + 1)]
        JCOUNT = [1 << e for e in range(LOG2_N + 1)]
        MASKS = [0] + [((1 << k) - 1) ^ (1 << (k - 1)) for k in range(1, LOG2_N + 1)]
        _sort_rows_transpose_kernel[(M,)](
            x, out, M, N,
            BLOCK_SIZE=BLOCK_SIZE, LOG2_N=LOG2_N,
            HALF=HALF, JCOUNT=JCOUNT, MASKS=MASKS,
        )
        return out
