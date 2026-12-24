import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_2d_kernel(
    x_ptr,
    out_ptr,
    M,          # X dim0
    N,          # X dim1
    BM,
    BN,
    EVEN_M,
    EVEN_N,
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
    # gather x[k, j]
    x_tile = tl.load(x_ptr + offs_k[:, None] * N + offs_j[None, :], mask=mask)
    # x_tile[k, j]; cumsum over k (axis 0)
    cum = tl.cumsum(x_tile, axis=0)
    # store to out[j, k]
    tl.store(out_ptr + offs_j[:, None] * M + offs_k[None, :], cum.T, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        if x.dim() == 2 and self.dim1 == 0 and self.dim2 == 1:
            M, N = x.shape
            out = torch.empty((N, M), device=x.device, dtype=x.dtype)
            BM = min(32, triton.next_power_of_2(N))
            BN = min(32, triton.next_power_of_2(M))
            grid = (triton.cdiv(N, BM), triton.cdiv(M, BN))
            _transpose_cumsum_2d_kernel[grid](
                x, out, M, N, BM, BN,
                (N % BM == 0), (M % BN == 0),
            )
            return out
        # Exact fallback for any non-2D / non-swap configuration (correctness only).
        y = torch.transpose(x, self.dim1, self.dim2)
        y = torch.cumsum(y, dim=self.dim2)
        return y


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
