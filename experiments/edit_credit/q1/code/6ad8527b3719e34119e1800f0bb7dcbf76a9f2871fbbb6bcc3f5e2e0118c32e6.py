import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_rowmin_kernel(X, OUT,
                         M, N,
                         BLOCK_N: tl.constexpr):
    # X, OUT: (M, N) 2D contiguous. Reference operator (dim=1):
    #   sorted, _ = sort(x, dim=1); amin(sorted, dim=1) == amin(x, dim=1)
    #   out = minimum(x, broadcast(amin))   -> clamp each element to its row min
    # Single pass: reduce the row minimum, then write the clamped result.
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    row_min = tl.full((BLOCK_N,), float('inf'), tl.float32)
    for start in range(0, N, BLOCK_N):
        cur = start + offs_n
        msk = cur < N
        val = tl.load(X + pid_m * N + cur, mask=msk, other=float('inf'))
        row_min = tl.minimum(row_min, val)
    rmin = tl.min(row_min, axis=0)
    tl.store(OUT + pid_m * N + offs_n, tl.minimum(row_min, rmin), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        OUT = x.new_empty(x.shape)
        BLOCK_N = triton.next_power_of_2(N)
        _clamp_rowmin_kernel[(M,)](x, OUT, M, N, BLOCK_N=BLOCK_N)
        return OUT
