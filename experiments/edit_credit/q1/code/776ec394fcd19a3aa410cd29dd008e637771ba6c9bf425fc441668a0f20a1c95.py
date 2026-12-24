import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_2d(
    X,
    Out,
    M,          # original rows (64)
    N,          # original cols (128)
    BM: tl.constexpr,   # >= M, covers all rows in one tile
    BN: tl.constexpr,
):
    # X (M, N) row-major. out (N, M) row-major.
    # out[n, m] = sum_{k<=m} x[k, n]
    # Each program handles BN output columns n; loads full row range [0, M)
    # and cumsums along the row axis (axis 0) for a full prefix per column.
    pid_n = tl.program_id(0)

    offs_m = tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    m_mask = offs_m < M
    # tile x[k, n], shape (BM, BN)
    ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=m_mask[:, None], other=0.0)  # (BM, BN)

    # prefix over rows k, per column n -> c[m, n]
    c = tl.cumsum(x, axis=0)  # (BM, BN)

    # store out[n, m]; element (m, n) of c goes to Out[n, m]
    optrs = Out + offs_n[None, :] * M + offs_m[:, None]
    tl.store(optrs, c, mask=m_mask[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        M, N = x.shape[0], x.shape[1]
        out = torch.empty((N, M), dtype=x.dtype, device=x.device)

        BM = 64
        BN = 32
        grid = (triton.cdiv(N, BN),)
        _transpose_cumsum_2d[grid](x, out, M, N, BM=BM, BN=BN)
        return out
