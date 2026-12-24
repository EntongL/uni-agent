import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_gemm_kernel(
    x_ptr,          # [M, K]  input
    w_ptr,          # [N, K]  weight (nn.Linear)
    b_ptr,          # [N]     bias
    y_ptr,          # [M, N]  output (layer_normed)
    M, N, K,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)

    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + row * K + offs_k
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        xk = tl.load(x_ptrs, mask=offs_k < K, other=0.0)
        wk = tl.load(w_ptrs, mask=(offs_k[None, :] < K) & n_mask[:, None], other=0.0)
        acc += tl.sum(wk * xk[None, :], axis=1)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc = acc + bias

    mean = tl.sum(acc) / N
    centered = acc - mean
    var = tl.sum(centered * centered) / N
    rstd = 1.0 / tl.sqrt(var + 1e-5)

    out = centered * rstd
    tl.store(y_ptr + row * N + offs_n, out.to(y_ptr.dtype.element_ty), mask=n_mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )
        self.num_layers = num_layers

    def forward(self, x):
        cur = x
        for layer in self.layers.values():
            M, K = cur.shape
            N = layer.out_features
            w = layer.weight
            b = layer.bias
            y = torch.empty((M, N), dtype=cur.dtype, device=cur.device)
            BLOCK_K = _next_pow2(K)
            BLOCK_N = _next_pow2(N)
            _ln_gemm_kernel[(M,)](
                cur, w, b, y,
                M, N, K,
                BLOCK_K=BLOCK_K,
                BLOCK_N=BLOCK_N,
            )
            cur = y
        return cur
