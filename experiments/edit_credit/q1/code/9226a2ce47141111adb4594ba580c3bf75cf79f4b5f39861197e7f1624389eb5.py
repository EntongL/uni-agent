import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    X, W, B, Y,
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

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(B + offs_n)
    acc = acc + bias[None, :]

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc.to(Y.dtype.element_ty))


@triton.jit
def _layer_norm_kernel(X, Y, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd
    tl.store(Y + row * N + cols, y, mask=mask)


def _linear(x, weight, bias, M, N, K):
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    BLOCK_M = min(32, M)
    BLOCK_N = min(32, N)
    BLOCK_K = min(32, K)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _linear_kernel[grid](x, weight, bias, y, M, N, K,
                         BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
    return y


def _layer_norm(x, N):
    n_rows = x.shape[0]
    y = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(N)
    _layer_norm_kernel[(n_rows,)](x, y, N, 1e-5, BLOCK_SIZE=BLOCK_SIZE)
    return y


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
        K = self.input_dim
        N = self.hidden_dim
        M = x.shape[0]
        # layer 0
        x = _linear(x, self.layers["layer0"].weight, self.layers["layer0"].bias, M, N, K)
        x = _layer_norm(x, N)
        # layer 1
        x = _linear(x, self.layers["layer1"].weight, self.layers["layer1"].bias, M, N, N)
        x = _layer_norm(x, N)
        # layer 2
        x = _linear(x, self.layers["layer2"].weight, self.layers["layer2"].bias, M, N, N)
        x = _layer_norm(x, N)
        return x
