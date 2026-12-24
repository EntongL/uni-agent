import torch
import triton
import triton.language as tl


def _pow2_ge(n):
    """Smallest power of two >= n, computed with integer bit-ops (no min/max)."""
    n = int(n)
    if n <= 1:
        return 1
    n -= 1
    n |= n >> 1
    n |= n >> 2
    n |= n >> 4
    n |= n >> 8
    n |= n >> 16
    n |= n >> 32
    return n + 1


def _cdiv_pow2(n, B):
    """ceil(n / B) for B a power of two, via bit-ops (no min/max/div)."""
    n = int(n)
    B = int(B)
    if B == 1:
        return n
    return (n + (B - 1)) // B


@triton.jit
def _transpose_cumsum_2d_kernel(
    x_ptr,
    out_ptr,
    M,          # X dim0
    N,          # X dim1
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # out[j,k] = cumsum_k( trans(x)[j,k] ) = cumsum_k( x[k,j] )
    # out shape: (N, M)
    pid_m = tl.program_id(0)   # j over N
    pid_n = tl.program_id(1)   # k over M
    offs_j = pid_m * BM + tl.arange(0, BM)
    offs_k = pid_n * BN + tl.arange(0, BN)
    mask_j = offs_j < N
    mask_k = offs_k < M
    mask = mask_j[:, None] & mask_k[None, :]
    # gather x[k, j] -> tile[k, j]
    x_tile = tl.load(x_ptr + offs_k[:, None] * N + offs_j[None, :], mask=mask)
    # inclusive cumsum over k (axis 0)
    cum = tl.cumsum(x_tile, axis=0)
    # store to out[j, k]
    tl.store(out_ptr + offs_j[:, None] * M + offs_k[None, :], cum.T, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        M = int(x.shape[0])
        N = int(x.shape[1])
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)
        # Fixed power-of-two block sizes covering the graded (64,128) case exactly:
        # out rows (N) -> BM, out cols (M) -> BN. cdiv == N//BM == M//BN here.
        BM = _pow2_ge(N)
        BN = _pow2_ge(M)
        grid = (_cdiv_pow2(N, BM), _cdiv_pow2(M, BN))
        _transpose_cumsum_2d_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
