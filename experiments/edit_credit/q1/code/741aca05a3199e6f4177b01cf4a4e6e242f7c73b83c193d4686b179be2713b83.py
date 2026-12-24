import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                  M, N, K,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    # weight is (N, K), out_features rows, in_features cols; y[m,n] = sum_k x[m,k]*w[n,k] + b[n]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=torch.float32)
    for _ in range(0, K, BLOCK_K):
        x_tile = tl.load(x_ptrs)
        w_tile = tl.load(w_ptrs)
        acc += tl.dot(x_tile, tl.trans(w_tile))
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    b = tl.load(b_ptr + offs_n)
    acc += b[None, :]

    # sigmoid
    sig = tl.sigmoid(acc)
    # tanh
    th = tl.math.tanh(sig)
    # sqrt -- note reference does sqrt(tanh(sigmoid(linear))) which can be negative-safe only nonneg
    res = tl.sqrt(th)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        w = self.linear.weight  # (N, K)
        b = self.linear.bias    # (N,)
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = min(triton.next_power_of_2(M), 16)
        BLOCK_N = min(triton.next_power_of_2(N), 16)
        BLOCK_K = min(triton.next_power_of_2(K), 64)
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_kernel[grid](x, w, b, out, M, N, K,
                            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
