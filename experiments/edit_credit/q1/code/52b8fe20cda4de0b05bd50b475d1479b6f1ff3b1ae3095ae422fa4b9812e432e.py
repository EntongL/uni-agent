import torch
import triton
import triton.language as tl


@triton.jit
def _gt_triu_kernel(X, Out, M, N, KS, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    row_start = pid_m * BM
    col_start = pid_n * BN
    rows = row_start + tl.arange(0, BM)
    cols = col_start + tl.arange(0, BN)
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    vals = tl.load(X + rows[:, None] * N + cols[None, :], mask=mask, other=0)
    result = (vals > 0) & (cols[None, :] - rows[:, None] >= KS)
    tl.store(Out + rows[:, None] * N + cols[None, :], result.to(Out.dtype), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels: int, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        M, N = x.shape
        BM = 64
        BN = 128
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gt_triu_kernel[grid](x, out, M, N, self.kernel_size, BM=BM, BN=BN)
        return out
