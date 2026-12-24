import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_2d(
    X,
    Out,
    M,          # original rows (64)
    N,          # original cols (128)
    BM: tl.constexpr,   # >= M, power-of-two multiple covering all rows
    BN: tl.constexpr,
):
    # X (M, N) row-major. out (N, M) row-major.
    # out[n, m] = sum_{k<=m} x[k, n]
    # Each program handles BN output columns n; loads full row range [0, M)
    # (single tile since BM >= M) and cumsums along the row axis for a full prefix.
    pid_n = tl.program_id(0)

    offs_m = tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    m_mask = offs_m < M
    # tile x[k, n], shape (BM, BN)
    ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=m_mask[:, None], other=0.0)  # (BM, BN)

    # cumsum along row axis (k) -> full prefix across all M rows
    xT = tl.trans(x)            # (BN, BM)
    c = tl.cumsum(xT, axis=1)   # (BN, BM) prefix over m
    c = tl.trans(c)             # (BM, BN)  c[m, n] = prefix

    # store out[n, m]
    optrs = Out + offs_n[:, None] * M + offs_m[None, :]
    tl.store(optrs, tl.trans(c), mask=m_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        out = torch.empty((N, M), dtype=x.dtype, device=x.device)

        BM = triton.next_power_of_2(max(M, 1))
        BN = 64
        grid = (triton.cdiv(N, BN),)
        _transpose_cumsum_2d[grid](x, out, M, N, BM=BM, BN=BN)
        return out
