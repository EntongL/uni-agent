import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_layernorm_kernel(X, W, B, Out,
                             M, N, K,
                             BLOCK_M: tl.constexpr,
                             BLOCK_N: tl.constexpr,
                             BLOCK_K: tl.constexpr,
                             EVEN_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        if EVEN_K:
            x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
            w = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0)
        else:
            kmask = offs_k < K
            x = tl.load(x_ptrs, mask=mask_m[:, None] & kmask[None, :], other=0.0)
            w = tl.load(w_ptrs, mask=mask_n[:, None] & kmask[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
        offs_k += BLOCK_K

    b = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += b[None, :]

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _layernorm_kernel(X, Out,
                      M, N,
                      eps,
                      BLOCK_M: tl.constexpr,
                      BLOCK_N: tl.constexpr,
                      EVEN_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    if EVEN_N:
        mask = mask_m[:, None]
    else:
        mask = mask_m[:, None] & (offs_n[None, :] < N)

    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=1) / N
    xc = x - mean[:, None]
    var = tl.sum(xc * xc, axis=1) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xc * rstd[:, None]
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], y.to(X.dtype.element_ty), mask=mask)


def _next_pow2(x):
    return max(1, triton.next_power_of_2(x))


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim

    def forward(self, x):
        cur = x
        eps = 1e-5
        for i in range(self.num_layers):
            layer = self.layers[f"layer{i}"]
            w = layer.weight  # [N, K]
            b = layer.bias    # [N]
            M, K = cur.shape
            N = w.shape[0]

            out = torch.empty((M, N), device=cur.device, dtype=cur.dtype)

            BLOCK_M = min(_next_pow2(M), 64)
            BLOCK_N = min(_next_pow2(N), 64)
            BLOCK_K = min(_next_pow2(K), 64)
            grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
            _linear_layernorm_kernel[grid](
                cur, w, b, out, M, N, K,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
                EVEN_K=(K % BLOCK_K == 0),
            )

            normed = torch.empty_like(out)
            LB_M = min(_next_pow2(M), 64)
            LB_N = min(_next_pow2(N), 64)
            grid2 = (triton.cdiv(M, LB_M), triton.cdiv(N, LB_N))
            _layernorm_kernel[grid2](
                out, normed, M, N, eps,
                BLOCK_M=LB_M, BLOCK_N=LB_N,
                EVEN_N=(N % LB_N == 0),
            )
            cur = normed
        return cur
