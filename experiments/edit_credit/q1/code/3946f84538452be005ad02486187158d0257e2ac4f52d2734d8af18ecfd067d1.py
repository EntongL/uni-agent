import torch
import triton
import triton.language as tl


@triton.jit
def _sort_rows_transpose_kernel(X, Y, M, N, BLOCK_SIZE, LOG2_N):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    ptr = X + pid * N + offs
    x = tl.load(ptr, mask=mask, other=float("inf"))

    # In-register bitonic sort (Battaglia network).
    # BLOCK_SIZE / LOG2_N are plain Python ints (not tl.constexpr) so the
    # range() loop bounds and 2**(k-1) are resolved at compile time. Powers of
    # two that index lanes use the runtime tl.exp2 float op (this Triton build
    # rejects int-typed constexpr arithmetic and constexpr list indexing).
    # j iterates 1 .. 2**(s-k). After the full sequence x is sorted ascending
    # in the register tile.
    for s in range(1, LOG2_N + 1):
        for k in range(s, 0, -1):
            half = 2 ** (k - 1)
            for j in range(1, 2 ** (s - k)):
                base = tl.exp2(j + k - 1, dtype=tl.float32).to(tl.int32)
                i1 = offs & (base - 1)
                i2 = i1 + half
                is1 = (i1 & half) == 0
                x1 = tl.where(is1, x, 0.0)
                x2 = tl.where(~is1, x, 0.0)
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
        _sort_rows_transpose_kernel[(M,)](x, out, M, N, BLOCK_SIZE, LOG2_N)
        return out
