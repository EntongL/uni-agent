import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_elementwise_kernel(X, W, B, OUT, M, N, K,
                               BK: tl.constexpr):
    # One program computes a single OUT element OUT[m, n] = sum_k X[m, k] * W[k, n] + B[n].
    # Fully elementwise: the only reduction is a 1D tl.sum over K (no tl.dot, no 3D broadcast).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m = pid_m
    n = pid_n
    acc = 0.0
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        mask_k = offs_k < K
        xk = tl.load(X + m * K + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        wk = tl.load(W + offs_k * N + n, mask=mask_k, other=0.0).to(tl.float32)
        acc += tl.sum(xk * wk)
    b = tl.load(B + n).to(tl.float32)
    tl.store(OUT + m * N + n, (acc + b).to(OUT.dtype.element_ty))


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
    BK = min(32, triton.next_power_of_2(K))
    grid = (M, N)
    _linear_elementwise_kernel[grid](x, w, b, out, M, N, K, BK=BK)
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
