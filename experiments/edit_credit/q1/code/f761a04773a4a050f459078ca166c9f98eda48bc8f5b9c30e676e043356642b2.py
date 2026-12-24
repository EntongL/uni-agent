import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_layernorm_kernel(
    X, W, B, Out,
    M, N, K,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_layer = tl.program_id(1)
    pid_m = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]   # (BLOCK_N, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs, mask=offs_m[:, None] < M, other=0.0).to(tl.float32)
        w = tl.load(w_ptrs, mask=offs_k[:, None] < K, other=0.0).to(tl.float32)
        acc = tl.dot(x, w, acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K * K

    bias = tl.load(B + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    mean = tl.sum(acc, axis=1) / N
    xhat = acc - mean[:, None]
    var = tl.sum(xhat * xhat, axis=1) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xhat * rstd[:, None]

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, y.to(Out.dtype.element_ty), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.weights = nn.ParameterList(
            [nn.Parameter(torch.empty(hidden_dim, input_dim if i == 0 else hidden_dim)) for i in range(num_layers)]
        )
        self.biases = nn.ParameterList(
            [nn.Parameter(torch.empty(hidden_dim)) for i in range(num_layers)]
        )

    def forward(self, x):
        M, K = x.shape
        N = self.hidden_dim
        x = x.contiguous()
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), self.num_layers)
        _fused_linear_layernorm_kernel[grid](
            x, self.weights, self.biases, out,
            M, N, K, 1e-5,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
