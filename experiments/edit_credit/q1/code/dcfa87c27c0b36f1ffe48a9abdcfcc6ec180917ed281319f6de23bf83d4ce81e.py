import torch
import triton
import triton.language as tl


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
    # out shape (N, M).  offs_j spans N (out rows), offs_k spans M (out cols).
    # x_tile[k,j] = x[k,j]  : row k (len BN) -> x dim0 *N ; col j (len BM) -> x dim1 *1
    # cum[k,j] = cumsum over axis 0 (k) of x_tile[k,j] ; cum.T -> [j,k] == out[j,k]
    pid_m = tl.program_id(0)   # j over N
    pid_n = tl.program_id(1)   # k over M
    offs_j = pid_m * BM + tl.arange(0, BM)
    offs_k = pid_n * BN + tl.arange(0, BN)
    mask_j = offs_j < N
    mask_k = offs_k < M
    mask = mask_j[:, None] & mask_k[None, :]
    x_tile = tl.load(x_ptr + offs_k[:, None] * N + offs_j[None, :], mask=mask)
    cum = tl.cumsum(x_tile, axis=0)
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
        grid = (128, 1)   # single j-tile covers N=128 ; single k-tile covers M=64
        _transpose_cumsum_2d_kernel[grid](x, out, M, N, BM=128, BN=64)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
