import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(X, OUT, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N
    sel = (offs_m[:, None] <= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]

    vals = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=sel, other=0.0)

    # number of selected (i <= j) elements strictly in earlier rows i < r
    # closed form: sum_{i=0}^{r-1} (N - i) = r*N - r*(r-1)//2
    r = offs_m
    r = tl.maximum(tl.minimum(r, M), 0)
    base = r * N - (r * (r - 1)) // 2

    # within-row running index of this selected element
    within = tl.cumsum(sel.to(tl.int32), axis=1) - 1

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

        BM = min(64, triton.next_power_of_2(max(1, M)))
        BN = min(64, triton.next_power_of_2(max(1, N)))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _triu_masked_select_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out
