import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    X, W, B, Y,
    M, N, K,
    BM: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n
    rk = tl.arange(0, BK)

    X_ptr = X + rm[:, None] * K + rk[None, :]
    W_ptr = W + rn * K + rk

    acc = tl.zeros((BM,), dtype=tl.float32)
    for _ in range(0, K, BK):
        x = tl.load(X_ptr, mask=rm[:, None] < M, other=0.0).to(tl.float32)
        w = tl.load(W_ptr, mask=rk < K, other=0.0).to(tl.float32)
        acc += tl.sum(x * w[None, :], axis=1)
        X_ptr += BK
        W_ptr += BK

    bias = tl.load(B + rn)
    acc += bias

    tl.store(Y + rm * N + rn, acc.to(Y.dtype.element_ty), mask=rm < M)


@triton.jit
def _layernorm_kernel(
    Y,
    M, N,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N

    x = tl.load(Y + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = tl.math.rsqrt(var + 1e-5)
    y = xc * rstd
    tl.store(Y + row * N + cols, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        M = x.shape[0]
        BM, BK = 16, 64
        for layer in self.layers.values():
            K = x.shape[1]
            N = layer.weight.shape[0]
            y = torch.empty((M, N), dtype=x.dtype, device=x.device)
            grid = (triton.cdiv(M, BM), N)
            _linear_kernel[grid](x, layer.weight, layer.bias, y, M, N, K, BM=BM, BK=BK)
            BLOCK = triton.next_power_of_2(N)
            _layernorm_kernel[(M,)](y, M, N, BLOCK=BLOCK)
            x = y
        return x
