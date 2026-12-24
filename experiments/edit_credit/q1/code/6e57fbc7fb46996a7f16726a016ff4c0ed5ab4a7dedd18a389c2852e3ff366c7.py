import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_kernel(x1_ptr, x2_ptr, out_ptr, D1, D2, M, N,
                  BM: tl.constexpr, BN: tl.constexpr):
    # out[m, n] = x1[n, m]         for m < D1
    # out[m, n] = x2[n, m - D1]    for D1 <= m < D1 + D2
    # out contiguous (row-major): flat m * N + n
    pid_i = tl.program_id(0)   # n-tile (batch rows of x)
    pid_j = tl.program_id(1)   # m-tile (dim cols of out)
    n = pid_i * BM + tl.arange(0, BM)   # rows of x
    m = pid_j * BN + tl.arange(0, BN)   # dim cols of out
    mrow = m[None, :]
    r1 = mrow < D1
    # source flat: x1[n, m]      -> n[:,None]*D1 + m
    #              x2[n, m-D1]   -> n[:,None]*D2 + (m-D1)
    a = tl.load(x1_ptr + n[:, None] * D1 + mrow,
                mask=(n[:, None] < N) & r1, other=0.0)
    b = tl.load(x2_ptr + n[:, None] * D2 + (mrow - D1),
                mask=(n[:, None] < N) & (mrow >= D1) & (mrow < M), other=0.0)
    v = tl.where(r1, a, b)                                   # (BM, BN)
    ooff = (m[None, :] * N + n[:, None]) + (pid_j * BN * N) + (pid_i * BM)
    tl.store(out_ptr + ooff, v,
             mask=(n[:, None] < N) & (mrow < M))


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        N = x1.shape[0]
        D1 = x1.shape[1]
        D2 = x2.shape[1]
        M = D1 + D2
        out = torch.empty((M, N), device=x1.device, dtype=x1.dtype)
        BM = min(triton.next_power_of_2(N), 32)
        BN = min(triton.next_power_of_2(M), 32)
        _cat_t_kernel[(triton.cdiv(N, BM), triton.cdiv(M, BN))](
            x1, x2, out, D1, D2, M, N, BM=BM, BN=BN)
        return out
