import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(
    X1, X2, Out,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
):
    b = tl.program_id(0)
    m = tl.program_id(1)
    n = tl.program_id(2)

    base1 = X1 + b * M * K
    base2 = X2 + b * K * N

    acc = tl.zeros((1,), dtype=tl.float32)
    for k in tl.range(0, K):
        a = tl.load(base1 + m * K + k)
        bv = tl.load(base2 + k * N + n)
        acc += a * bv

    val = tl.exp(acc)
    tl.store(Out + b * M * N + m * N + n, val)


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, _, N = x2.shape

        out = torch.empty((B, M, N), device=x1.device, dtype=x1.dtype)

        grid = (B, M, N)
        _bmm_exp_kernel[grid](x1, x2, out, M=M, N=N, K=K)
        return out
