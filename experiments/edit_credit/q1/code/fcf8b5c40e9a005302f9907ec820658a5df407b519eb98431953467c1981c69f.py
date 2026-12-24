import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, B, Y, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_k[:, None] * N + offs_n[None, :]

    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
        b = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K * N

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += bias[None, :]

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _layernorm_kernel(X, Y, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    ybase = Y + row * N

    mean = 0.0
    var = 0.0
    for off in range(0, N, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
        mean += tl.sum(x, axis=0)
        var += tl.sum(x * x, axis=0)

    mean = mean / N
    var = var / N - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    for off in range(0, N, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        tl.store(ybase + cols, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        x = x.contiguous()
        eps = 1e-5
        for layer in self.layers.values():
            weight = layer.weight
            bias = layer.bias
            M, K = x.shape
            N = weight.shape[0]
            y = torch.empty((M, N), device=x.device, dtype=x.dtype)
            BLOCK_M = min(64, max(16, triton.next_power_of_2(M)))
            BLOCK_N = min(64, max(16, triton.next_power_of_2(N)))
            BLOCK_K = min(32, max(16, triton.next_power_of_2(K)))
            grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
            _linear_kernel[grid](x, weight, bias, y, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K)

            ln_out = torch.empty_like(y)
            BLOCK = min(1024, max(16, triton.next_power_of_2(N)))
            _layernorm_kernel[(M,)](y, ln_out, N, eps, BLOCK)
            x = ln_out
        return x
