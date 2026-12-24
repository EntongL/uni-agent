import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    x_ptr,          # (M, K)
    w_ptr,          # (N, K)  -- weight stored as [out_features, in_features]
    bias_ptr,       # (N,)
    out_ptr,        # (M, N)
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    NACC: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    a0 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    a1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    a2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    a3 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    n_iter = tl.cdiv(K, BLOCK_K)
    for it in range(0, n_iter):
        if EVEN_K:
            a = tl.load(x_ptrs)
            b = tl.load(w_ptrs)
        else:
            a = tl.load(x_ptrs, mask=offs_k[None, :] < K, other=0.0)
            b = tl.load(w_ptrs, mask=offs_k[:, None] < K, other=0.0)
        r = it % NACC
        if r == 0:
            a0 = tl.dot(a, b, a0)
        elif r == 1:
            a1 = tl.dot(a, b, a1)
        elif r == 2:
            a2 = tl.dot(a, b, a2)
        else:
            a3 = tl.dot(a, b, a3)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    acc = a0 + a1 + a2 + a3

    bias = tl.load(bias_ptr + offs_n)
    acc += bias[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=out_mask)


def _run_linear(x, weight, bias):
    M, K = x.shape
    N = weight.shape[0]
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    BLOCK_M = 16
    BLOCK_N = 64
    BLOCK_K = 32
    EVEN_K = (K % BLOCK_K == 0)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _linear_kernel[grid](
        x, weight, bias, out,
        M, N, K,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        EVEN_K=EVEN_K,
        NACC=4,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        h = _run_linear(x, self.weight1, self.bias1)
        out = _run_linear(h, self.weight2, self.bias2)
        return out
