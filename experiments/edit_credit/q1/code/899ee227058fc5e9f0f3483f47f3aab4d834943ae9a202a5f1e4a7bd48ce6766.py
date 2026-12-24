import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    X, W, B, Out,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]   # (BLOCK_M, BLOCK_K)
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]   # (BLOCK_N, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs, mask=offs_m[:, None] < M, other=0.0).to(tl.float32)
        w = tl.load(w_ptrs, mask=offs_n[:, None] < N, other=0.0).to(tl.float32)
        acc = tl.dot(x, tl.trans(w), acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(B + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]
    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(Out.dtype.element_ty), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@triton.jit
def _layer_norm_kernel(
    X, Out,
    N, eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    xhat = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xhat * xhat, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xhat * rstd
    tl.store(Out + row * N + cols, y.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        for layer in self.layers.values():
            M, K = x.shape
            N = layer.out_features
            x = x.contiguous()
            out = torch.empty((M, N), device=x.device, dtype=x.dtype)
            BLOCK_M = 16
            BLOCK_N = 16
            BLOCK_K = 16
            grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
            _linear_kernel[grid](x, layer.weight, layer.bias, out, M, N, K,
                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
            ln = torch.empty_like(out)
            _layer_norm_kernel[(M,)](out, ln, N, 1e-5, BLOCK_N=triton.next_power_of_2(N))
            x = ln
        return x
