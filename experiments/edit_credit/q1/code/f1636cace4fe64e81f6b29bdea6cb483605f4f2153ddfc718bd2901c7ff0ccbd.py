import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_matmul_mul_kernel(X, W, Bias, Out,
                            M, N, K,
                            BLOCK_M: tl.constexpr,
                            BLOCK_N: tl.constexpr,
                            BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    # W is (N, K); we need W^T so W[k, n] = W_ptr[n, k]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs, mask=mask_m[:, None] & (offs_k[None, :] < K), other=0.0)
        b = tl.load(w_ptrs, mask=mask_n[None, :] & (offs_k[:, None] < K), other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    # triu: keep upper triangle where col index >= row index
    triu_mask = offs_m[:, None] <= offs_n[None, :]
    acc = tl.where(triu_mask, acc, 0.0)

    # mul by bias (N,)
    bias = tl.load(Bias + offs_n, mask=mask_n, other=0.0)
    acc = acc * bias[None, :]

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.in_features
        N = self.out_features

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = max(16, triton.next_power_of_2(K))

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_matmul_mul_kernel[grid](x, self.weight, self.bias, out,
                                      M, N, K,
                                      BLOCK_M=BLOCK_M,
                                      BLOCK_N=BLOCK_N,
                                      BLOCK_K=BLOCK_K)
        return out
