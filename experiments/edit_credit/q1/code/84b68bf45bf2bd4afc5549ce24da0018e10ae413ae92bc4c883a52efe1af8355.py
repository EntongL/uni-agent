import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_elementwise_kernel(X, W, B, OUT, M, N, K,
                               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # One program computes a (BM x BN) tile of OUT = X @ W^T + B,
    # as a masked elementwise sum over K (no tl.dot).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        b = tl.load(W + offs_k[:, None] * N + offs_n[None, :],
                    mask=mask_k[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
    bias = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += bias[None, :]
    out_ptr = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr, acc.to(OUT.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _layernorm_kernel(X, Y, M, N, eps,
                      BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    ybase = Y + row * N
    mean = 0.0
    var = 0.0
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        mean += tl.sum(x)
        var += tl.sum(x * x)
    mean = mean / N
    var = var / N - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        tl.store(ybase + idx, y.to(Y.dtype.element_ty), mask=mask)


def _linear_triton(x, w, b):
    M, K = x.shape
    N = w.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    BM = 16
    BN = 16
    BK = 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _linear_elementwise_kernel[grid](x, w, b, out, M, N, K, BM=BM, BN=BN, BK=BK)
    return out


def _layer_norm_triton(x, N, eps):
    M = x.shape[0]
    y = torch.empty_like(x)
    BLOCK = min(1024, triton.next_power_of_2(N))
    _layernorm_kernel[(M,)](x, y, M, N, eps, BLOCK=BLOCK)
    return y


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )

    def forward(self, x):
        for layer in self.layers.values():
            w = layer.weight
            b = layer.bias
            x = _linear_triton(x, w, b)
            x = _layer_norm_triton(x, x.shape[1], 1e-5)
        return x
