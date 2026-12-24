import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, Y, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = W + (offs_n[None, :] * K) + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc += tl.sum(x[:, :, None] * w[None, :, :], axis=1)
        x_ptrs += BK
        w_ptrs += BK

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _layer_norm_kernel(X, Y, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd
    tl.store(Y + row * N + offs, y.to(Y.dtype.element_ty), mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _linear(x, weight):
    M, K = x.shape
    N = weight.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    BM = min(16, triton.next_power_of_2(M))
    BN = min(16, triton.next_power_of_2(N))
    BK = min(16, triton.next_power_of_2(K))
    grid = ((M + BM - 1) // BM, (N + BN - 1) // BN)
    _linear_kernel[grid](x, weight, out, M, N, K, BM=BM, BN=BN, BK=BK)
    return out


def _layer_norm(x):
    M, N = x.shape
    out = torch.empty_like(x)
    _layer_norm_kernel[(M,)](x, out, N, 1e-5, BLOCK=_next_pow2(N))
    return out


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
            if w.device != x.device:
                w = w.to(x.device)
            x = _linear(x, w)
            x = _layer_norm(x)
        return x
