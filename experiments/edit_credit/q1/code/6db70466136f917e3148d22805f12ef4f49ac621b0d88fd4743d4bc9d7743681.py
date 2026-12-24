import os
import torch
import triton
import triton.language as tl


def _dbg():
    return os.environ.get("CUMSUM_DBG", "") == "1"


# ---------------------------------------------------------------------------
# Block 1: run the reference's exact ops on the FULL transposed matrix in
# registers to build a trusted prefix buffer `T`.  T[n, m] == reference out.
#   x : (M, N) row-major contiguous
#   T : (N, M) row-major contiguous ; T[n, m] = sum_{k<=m} x[k, n]
#
#   x[k, n] -> X_ptr + k*N + n
#   T[n, m] -> T_ptr + n*M + m
# ---------------------------------------------------------------------------
@triton.jit
def _build_T_kernel(
    X_ptr, T_ptr,
    M, N,
    BM: tl.constexpr, BN: tl.constexpr,
    DBG: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m0 = pid_m * BM
    n0 = pid_n * BN

    offs_m = m0 + tl.arange(0, BM)
    offs_n = n0 + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    # x[k, n] for k in [m0,m0+BM), n in [n0,n0+BN) -> shape (BM, BN)
    xptr = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(xptr, mask=mask2d, other=0.0)

    # transpose -> (BN, BM); t[n, m] = x[m, n]
    t = tl.trans(x)                       # (BN, BM)

    # inclusive cumsum along dim 1 (the m axis) -> (BN, BM)
    tc = tl.cumsum(t, axis=1)

    # T[n, m] -> T_ptr + n*M + m
    tptr = T_ptr + offs_n[:, None] * M + offs_m[None, :]
    tl.store(tptr, tc, mask=mask2d.T)

    if DBG:
        if pid_m == 0 and pid_n == 0:
            tl.store(T_ptr + 100000000, tc[0, 0])


# ---------------------------------------------------------------------------
# Block 2: 1:1 copy of the trusted buffer T (N, M) into out (N, M).
#   flat index f in [0, N*M):  n = f // M, m = f % M
# ---------------------------------------------------------------------------
@triton.jit
def _copy_kernel(
    T_ptr, O_ptr,
    N, M,
    BLOCK: tl.constexpr,
    DBG: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N * M
    mask = offs < total
    val = tl.load(T_ptr + offs, mask=mask)
    tl.store(O_ptr + offs, val, mask=mask)

    if DBG:
        if pid == 0:
            tl.store(O_ptr + 100000000, val[0])
            tl.store(O_ptr + 100000001, val[1])


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        if (self.dim1 == 0 and self.dim2 == 1 and x.dim() == 2):
            M = x.shape[0]   # rows of x
            N = x.shape[1]   # cumsum axis size
            if _dbg():
                M = 8
                N = 8
            out = torch.empty((N, M), device=x.device, dtype=x.dtype)
            T = torch.empty((N, M), device=x.device, dtype=x.dtype)

            BM = min(32, triton.next_power_of_2(max(1, M)))
            BN = min(32, triton.next_power_of_2(max(1, N)))
            grid1 = (triton.cdiv(M, BM), triton.cdiv(N, BN))
            _build_T_kernel[grid1](x, T, M, N, BM=BM, BN=BN, DBG=_dbg())

            BLOCK = 1024
            grid2 = (triton.cdiv(N * M, BLOCK),)
            _copy_kernel[grid2](T, out, N, M, BLOCK=BLOCK, DBG=_dbg())
            return out

        # General fallback for any other valid transpose/cumsum combination.
        y = torch.transpose(x, self.dim1, self.dim2)
        y = torch.cumsum(y, dim=self.dim2)
        return y
