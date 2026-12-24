import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mlp_kernel(X, W1, B1, W2, B2, OUT,
                M, N, K,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w1_ptrs = W1 + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w1_ptrs)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BK
        w1_ptrs += BK

    b1 = tl.load(B1 + offs_n)
    h = acc + b1[None, :]
    # tanh(h) / 2 via exp
    e = tl.exp(-2.0 * h)
    h = (1.0 - e) / (1.0 + e) * 0.5

    # second GEMM: OUT[m,0] = sum_j h[m,j] * W2[0,j] + B2[0]
    offs_j = tl.arange(0, BN)
    w2 = tl.load(W2 + offs_j)
    b2 = tl.load(B2)
    out_val = tl.sum(h * w2[None, :], axis=1) + b2

    out_ptrs = OUT + offs_m
    tl.store(out_ptrs, out_val)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.hidden_size
        W1 = self.input_layer.weight
        B1 = self.input_layer.bias
        W2 = self.output_layer.weight
        B2 = self.output_layer.bias

        out = torch.empty((M, 1), device=x.device, dtype=x.dtype)

        BM = _next_pow2(max(1, min(16, M)))
        BN = _next_pow2(max(1, min(16, N)))
        BK = _next_pow2(max(1, min(16, K)))

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mlp_kernel[grid](x, W1, B1, W2, B2, out, M, N, K,
                          BM=BM, BN=BN, BK=BK)
        return out
