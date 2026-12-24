import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, B, OUT,
                   M, N, K,
                   BK: tl.constexpr):
    row = tl.program_id(0)

    offs_k = tl.arange(0, BK)
    x_row = tl.load(X + row * K + offs_k)

    for n in range(N):
        w_row = tl.load(W + n * K + offs_k)
        val = tl.sum(x_row * w_row) + tl.load(B + n)
        tl.store(OUT + row * N + n, val.to(OUT.dtype.element_ty))


def _linear(x, weight, bias):
    # x: (M, K), weight: (N, K), bias: (N,) -> (M, N)
    M, K = x.shape
    N = weight.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    BK = triton.next_power_of_2(K)
    _linear_kernel[(M,)](x, weight, bias, out, M, N, K, BK=BK)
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
