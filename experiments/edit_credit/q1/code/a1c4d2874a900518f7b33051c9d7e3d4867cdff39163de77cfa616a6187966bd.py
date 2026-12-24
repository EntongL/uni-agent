import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(X1, X2, Out,
                    M, N, K,
                    BK: tl.constexpr):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    b = tl.program_id(2)

    offs_k = tl.arange(0, BK)
    mask = offs_k < K

    a = tl.load(X1 + b * M * K + pid_i * K + offs_k, mask=mask, other=0.0).to(tl.float32)
    bv = tl.load(X2 + b * K * N + offs_k * N + pid_j, mask=mask, other=0.0).to(tl.float32)

    A = a[:, None]
    Bm = bv[None, :]
    C = tl.dot(A, Bm)
    val = tl.exp(C[0, 0])
    tl.store(Out + b * M * N + pid_i * N + pid_j, val)


def _pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, K2, N = x2.shape
        out = torch.empty((B, M, N), dtype=x1.dtype, device=x1.device)

        BK = _pow2(K)
        grid = (M, N, B)
        _bmm_exp_kernel[grid](x1, x2, out, M, N, K, BK=BK)
        return out
