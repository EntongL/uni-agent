import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, B, OUT,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n)
    acc += bias[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty))


def _linear(x, weight, bias):
    # x: (M, K), weight: (N, K), bias: (N,) -> (M, N)
    M, K = x.shape
    N = weight.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    BM = 16 if M < 16 else 32
    BN = 16 if N < 16 else 32
    BK = 16 if K < 16 else 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _linear_kernel[grid](x, weight, bias, out, M, N, K, BM=BM, BN=BN, BK=BK)
    return out


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Replicate nn.Linear parameter initialisation exactly.
        a = math.sqrt(5)
        self.in_weight = nn.Parameter(
            torch.empty(hidden_size, input_size, dtype=torch.float32).uniform_(-1 / a, 1 / a))
        self.in_bias = nn.Parameter(
            torch.empty(hidden_size, dtype=torch.float32).uniform_(-1 / a, 1 / a))
        self.out_weight = nn.Parameter(
            torch.empty(1, hidden_size, dtype=torch.float32).uniform_(-1 / a, 1 / a))
        self.out_bias = nn.Parameter(
            torch.empty(1, dtype=torch.float32).uniform_(-1 / a, 1 / a))

    def forward(self, x):
        h = _linear(x, self.in_weight, self.in_bias)
        h = torch.tanh(h)
        h = h / 2
        y = _linear(h, self.out_weight, self.out_bias)
        return y
