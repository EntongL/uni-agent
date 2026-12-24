import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_tanh_pow_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EXPO: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k in tl.range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]
        if EVEN_M and EVEN_K:
            xk = tl.load(x_ptrs)
            wk = tl.load(w_ptrs)
        else:
            xk = tl.load(x_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
            wk = tl.load(w_ptrs, mask=(offs_n[None, :] < N) & (offs_k[:, None] < K), other=0.0)
        acc += tl.dot(xk, wk)

    b_ptrs = b_ptr + offs_n
    bias = tl.load(b_ptrs, mask=offs_n < N, other=0.0)
    acc = acc + bias[None, :]

    # tanh
    acc = 2.0 * tl.sigmoid(2.0 * acc) - 1.0
    # pow EXPO (small positive integer exponent) via explicit multiplication
    if EXPO == 1:
        acc = acc
    elif EXPO == 2:
        acc = acc * acc
    elif EXPO == 3:
        acc = acc * acc * acc
    elif EXPO == 4:
        acc = acc * acc
        acc = acc * acc
    else:
        p = acc
        for _e in tl.static_range(1, EXPO):
            p = p * acc
        acc = p

    y_ptrs = y_ptr + offs_m[:, None] * N + offs_n[None, :]
    if EVEN_M:
        tl.store(y_ptrs, acc)
    else:
        tl.store(y_ptrs, acc, mask=offs_m[:, None] < M)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.exponent = int(exponent)
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x2d = x.reshape(-1, self.in_features)
        M, K = x2d.shape
        N = self.out_features

        y = torch.empty((M, N), device=x2d.device, dtype=x2d.dtype)

        BLOCK_M = 32 if M > 32 else max(16, triton.next_power_of_2(M))
        BLOCK_N = 32 if N > 32 else max(16, triton.next_power_of_2(N))
        BLOCK_K = 32 if K > 32 else max(16, triton.next_power_of_2(K))

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_linear_tanh_pow_kernel[grid](
            x2d, self.linear.weight, self.linear.bias, y,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            EXPO=self.exponent,
            EVEN_M=(M % BLOCK_M == 0),
            EVEN_K=(K % BLOCK_K == 0),
        )
        return y.view(x.shape)
