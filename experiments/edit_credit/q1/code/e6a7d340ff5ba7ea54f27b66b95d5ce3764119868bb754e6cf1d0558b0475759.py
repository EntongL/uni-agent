import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum(
    X_ptr, O_ptr,
    M, N,
    BM: tl.constexpr, BN: tl.constexpr,
):
    # out[n, m] = sum_{m'<=m} X[m', n]   (cumsum along axis 0 of transposed tile)
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    n0 = pid_n * BN
    m0 = pid_m * BM
    offs_n = n0 + tl.arange(0, BN)
    offs_m = m0 + tl.arange(0, BM)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]
    # tile[m, n]
    xptr = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(xptr, mask=mask2d, other=0.0)
    # transposed tile: t[n, m] = x[m, n]
    t = tl.trans(x)
    # cumsum along axis 0 (the m direction) of the transposed tile
    tc = tl.cumsum(t, axis=0)
    tptr = O_ptr + offs_n[:, None] * M + offs_m[None, :]
    tl.store(tptr, tc, mask=mask2d.T)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        BM = min(128, triton.next_power_of_2(max(1, M)))
        BN = min(128, triton.next_power_of_2(max(1, N)))
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)
        _transpose_cumsum[(triton.cdiv(N, BN), triton.cdiv(M, BM))](x, out, M, N, BM=BM, BN=BN)
        return out
