import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, Y, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # One program per (row-tile, column-tile).  Load the x tile, take the
    # natural log with tl.log and the inclusive prefix sum along the row
    # axis with tl.cumsum, then store the result.  out[m, n] = sum_{i <= m}
    # log(x[i, n]).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    res = tl.cumsum(tl.log(x), axis=0)
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _log_cumsum_kernel[grid](x, y, M, N, BM=BM, BN=BN)
        return y
