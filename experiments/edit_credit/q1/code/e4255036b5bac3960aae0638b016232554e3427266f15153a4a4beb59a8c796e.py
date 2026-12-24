import torch
import triton
import triton.language as tl


@triton.jit
def _isin_kernel(X, V, OUT,
                 M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    mask_m = rm < M
    mask_n = rn < N

    # Membership is computed per row index: out[i, j] = (x[i] in values).
    x_vals = tl.load(X + rm, mask=mask_m, other=0)

    in_flag = tl.zeros((BM,), dtype=tl.int1)
    for i in range(0, K):
        v = tl.load(V + i)
        in_flag = in_flag | (x_vals == v)

    tile = in_flag[:, None] & mask_n[None, :]
    tl.store(OUT + rm[:, None] * N + rn[None, :], tile, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        values = values.contiguous()

        M = x.shape[0]
        N = y.shape[0]
        K = values.shape[0]

        out = torch.empty((M, N), dtype=torch.bool, device=x.device)
        if M == 0 or N == 0:
            return out

        BM = 16
        BN = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _isin_kernel[grid](x, values, out, M, N, K, BM=BM, BN=BN)
        return out
