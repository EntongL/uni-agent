import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softmax_logical_or_kernel(X, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=float('-inf'))
    x_max = tl.max(x, 1)
    x_exp = tl.exp(x - x_max[:, None])
    x_sum = tl.sum(x_exp, 1)
    x_softmax = x_exp / x_sum[:, None]

    # gather column 0 and column 1
    col0 = tl.sum(tl.where(offs_n[None, :] == 0, x_softmax, 0.0), 1)
    col1 = tl.sum(tl.where(offs_n[None, :] == 1, x_softmax, 0.0), 1)

    result = (col0 > 0.5) | (col1 > 0.5)
    tl.store(OUT + offs_m, result, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super(ModelNew, self).__init__()
        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        out = torch.empty(M, dtype=torch.bool, device=x.device)
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_logical_or_kernel[(1,)](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
