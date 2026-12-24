import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(X, OUT, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    r0 = pid_m * BM
    r = r0 + tl.arange(0, BM)
    c0 = pid_n * BN
    j = c0 + tl.arange(0, BN)

    mask_m = r < M
    mask_j = j < N
    sel = (r[:, None] <= j[None, :]) & mask_m[:, None] & mask_j[None, :]

    vals = tl.load(X + r[:, None] * N + j[None, :], mask=sel, other=0.0)

    # rank of a selected element (r, j) in full row-major triu order:
    #   (selected elements in earlier rows i < r)  +  (columns <= j in row r)
    #   = r*N - r*(r-1)//2   +   (j - r + 1)
    rr = tl.minimum(r, M - 1)
    rr = tl.maximum(rr, 0)
    base = rr * N - (rr * (rr - 1)) // 2
    within = j[None, :] - r[:, None] + 1
    idx = base[:, None] + within
    tl.store(OUT + idx, vals, mask=sel)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        K = (M * (2 * N - M + 1)) // 2
        out = torch.empty((K,), dtype=x.dtype, device=x.device)

        BM = min(32, triton.next_power_of_2(max(1, M)))
        BN = min(128, triton.next_power_of_2(max(1, N)))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _triu_masked_select_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out
