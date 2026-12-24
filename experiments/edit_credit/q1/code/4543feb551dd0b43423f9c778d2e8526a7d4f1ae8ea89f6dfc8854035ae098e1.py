import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_ln_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, K, N, eps,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # row-major linear: out[m, n] = sum_k x[m, k] * w[n, k] + b[n]
    # w stored as [N, K] (PyTorch Linear weight is [out_features, in_features])
    pid = tl.program_id(0)
    n0 = pid * BLOCK_N
    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        x_tile = tl.load(x_ptr + rows[:, None] * K + ks[None, :],
                         mask=(rows[:, None] < M) & (ks[None, :] < K), other=0.0)
        w_tile = tl.load(w_ptr + (n0 + cols[:, None]) * K + ks[None, :],
                         mask=(ks[None, :] < K), other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))
    b_tile = tl.load(b_ptr + n0 + cols)
    acc += b_tile[None, :]
    # layer norm over N (hidden_dim) for each row
    mean = tl.sum(acc, axis=1) / N
    diff = acc - mean[:, None]
    var = tl.sum(diff * diff, axis=1) / N
    inv = 1.0 / tl.sqrt(var + eps)
    y = diff * inv
    tl.store(out_ptr + rows[:, None] * N + (n0 + cols)[None, :], y,
             mask=(rows[:, None] < M) & ((n0 + cols)[None, :] < N))


@triton.jit
def _final_linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, K, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    n0 = pid * BLOCK_N
    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        x_tile = tl.load(x_ptr + rows[:, None] * K + ks[None, :],
                         mask=(rows[:, None] < M) & (ks[None, :] < K), other=0.0)
        w_tile = tl.load(w_ptr + (n0 + cols[:, None]) * K + ks[None, :],
                         mask=(ks[None, :] < K), other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))
    b_tile = tl.load(b_ptr + n0 + cols)
    acc += b_tile[None, :]
    tl.store(out_ptr + rows[:, None] * N + (n0 + cols)[None, :], acc,
             mask=(rows[:, None] < M) & ((n0 + cols)[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )

    def forward(self, x):
        M = x.shape[0]
        eps = 1e-5
        x = x.contiguous()
        out = x
        for i in range(self.num_layers):
            layer = self.layers[f"layer{i"]
            w = layer.weight  # [N, K]
            b = layer.bias    # [N]
            K = w.shape[1]
            N = w.shape[0]
            result = torch.empty((M, N), device=x.device, dtype=torch.float32)
            if i < self.num_layers - 1:
                # linear + layer norm
                BLOCK_N = N
                grid = (1,)
                _linear_ln_kernel[(grid,)](
                    x, w, b, result, M, K, N, eps,
                    BLOCK_M=128, BLOCK_N=BLOCK_N, BLOCK_K=64,
                )
            else:
                # final linear only
                BLOCK_N = N
                grid = (N // BLOCK_N,)
                _final_linear_kernel[(grid,)](
                    x, w, b, result, M, K, N,
                    BLOCK_M=128, BLOCK_N=BLOCK_N, BLOCK_K=64,
                )
            x = result
        return x
