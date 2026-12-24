import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(
    X1, X2, Out,
    B,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    base1 = X1 + pid_b * M * K
    base2 = X2 + pid_b * K * N

    offs_m = pid_m * 1 + tl.arange(0, M)
    offs_n = pid_n * 1 + tl.arange(0, N)
    offs_k = tl.arange(0, K)

    a = tl.load(base1 + offs_m[:, None] * K + offs_k[None, :])
    b = tl.load(base2 + offs_k[:, None] * N + offs_n[None, :])

    c = tl.dot(a, b)
    c = tl.exp(c)

    out_base = Out + pid_b * M * N
    tl.store(out_base + offs_m[:, None] * N + offs_n[None, :], c)


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, _, N = x2.shape

        out = torch.empty((B, M, N), device=x1.device, dtype=x1.dtype)

        grid = (B, M, N)
        _bmm_exp_kernel[grid](x1, x2, out, B, M=M, N=N, K=K)
        return out
