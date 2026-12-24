import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_col_kernel(X, Y, Out, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # Each program handles a (BM x BN) tile of the M x N matrix.
    # For every output column j in this tile, accumulate the count of rows i
    # where x[i, j] == y[i, j] (reduction over the M / row axis).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]

    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    x = tl.load(x_ptrs, mask=mask, other=0.0)
    y = tl.load(y_ptrs, mask=mask, other=0.0)

    eq = (x == y).to(tl.float32)
    tl.store(Out + offs_n, tl.sum(eq, axis=0), mask=offs_n < N)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = y.contiguous()
        M, N = x.shape
        out = torch.empty((N,), device=x.device, dtype=torch.float32)

        BM = 64
        BN = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _eq_sum_col_kernel[grid](x, y, out, M, N, BM=BM, BN=BN)
        return out
