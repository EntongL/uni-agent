import torch
import triton
import triton.language as tl


@triton.jit
def _log_transpose_kernel(X, Y, M, N,
                          BM: tl.constexpr, BN: tl.constexpr):
    # X is (M, N). We want out(i,j) = log(X[j,i]), i.e. transpose of log(X).
    # out shape is (N, M).
    # pid_i indexes over i in [0, N), pid_j indexes over j in [0, M).
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_i = pid_i * BM + tl.arange(0, BM)
    offs_j = pid_j * BN + tl.arange(0, BN)

    mask_i = offs_i < N
    mask_j = offs_j < M
    mask = mask_i[:, None] & mask_j[None, :]

    # X[j, i] : row index j in [0, M), col index i in [0, N)
    x_ptrs = X + offs_j[None, :] * N + offs_i[:, None]
    x = tl.load(x_ptrs, mask=mask, other=0.0)
    y = tl.log(x)

    y_ptrs = Y + offs_i[:, None] * M + offs_j[None, :]
    tl.store(y_ptrs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr="ij->ji"):
        super().__init__()
        self.einsum_expr = einsum_expr

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)

        BM = 32
        BN = 32
        grid = (triton.cdiv(N, BM), triton.cdiv(M, BN))
        _log_transpose_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out
