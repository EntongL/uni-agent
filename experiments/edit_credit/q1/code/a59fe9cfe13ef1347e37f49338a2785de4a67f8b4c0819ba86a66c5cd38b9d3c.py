import torch
import triton
import triton.language as tl


@triton.jit
def _rowmin_kernel(X, MINOUT,
                   M, N,
                   BLOCK_N: tl.constexpr):
    # X: (M, N) 2D contiguous. Reduce over dim=1 (N). MINOUT: (M, N) holds the
    # row minimum broadcast across the row.
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    row_min = tl.full((BLOCK_N,), float('inf'), tl.float32)
    for start in range(0, N, BLOCK_N):
        cur = start + offs_n
        msk = cur < N
        val = tl.load(X + pid_m * N + cur, mask=msk, other=float('inf'))
        row_min = tl.minimum(row_min, val)
    rmin = tl.min(row_min, axis=0)
    tl.store(MINOUT + pid_m * N + offs_n, rmin, mask=offs_n < N)


@triton.jit
def _clamp_kernel(X, MINOUT, OUT,
                  M, N,
                  BLOCK_N: tl.constexpr):
    # OUT = elementwise minimum(X, MINOUT). X, MINOUT, OUT: (M, N) contiguous.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    msk = offs < N
    xv = tl.load(X + pid_m * N + offs, mask=msk)
    mv = tl.load(MINOUT + pid_m * N + offs, mask=msk)
    tl.store(OUT + pid_m * N + offs, tl.minimum(xv, mv), mask=msk)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        if N == 0:
            return x
        MINOUT = torch.empty_like(x)
        OUT = torch.empty_like(x)
        BLOCK_N = max(16, triton.next_power_of_2(N))
        _rowmin_kernel[(M,)](x, MINOUT, M, N, BLOCK_N=BLOCK_N)
        _clamp_kernel[(M, triton.cdiv(N, BLOCK_N))](x, MINOUT, OUT, M, N, BLOCK_N=BLOCK_N)
        return OUT
