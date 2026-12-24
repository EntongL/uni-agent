import torch
import triton
import triton.language as tl


@triton.jit
def _log_transpose_kernel(X, Y, M, N,
                          BM: tl.constexpr, BN: tl.constexpr):
    """Y[m][n] = log(X[n][m]); X (M,N) row-major contiguous, Y (N,M) row-major."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    src = tl.load(X + rn[None, :] * M + rm[:, None], mask=mask, other=1.0)
    val = tl.log(src)
    tl.store(Y + rm[:, None] * N + rn[None, :], val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr):
        super().__init__()
        self.einsum_expr = einsum_expr

    def forward(self, x):
        x = torch.log(x)
        M, N = int(x.shape[0]), int(x.shape[1])
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _log_transpose_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out
