import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_matmul_mul_kernel(X, W, Bias, Out,
                            M, K, N,
                            BLOCK_M: tl.constexpr,
                            BLOCK_N: tl.constexpr,
                            BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    k_mask = offs_k[None, :] < K

    # x tile: (BLOCK_M, BLOCK_K) -> x[m, k]
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    # w tile: (BLOCK_K, BLOCK_N) -> w[k, n] = W[n, k]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    x = tl.load(x_ptrs, mask=k_mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptrs, mask=k_mask, other=0.0).to(tl.float32)

    # manual matmul reduction over K (K is small)
    acc = tl.sum(x[:, :, None] * w[None, :, :], axis=1)

    # triu of output: keep element where column index >= row index
    triu_mask = offs_n[None, :] >= offs_m[:, None]
    bias = tl.load(Bias + offs_n).to(tl.float32)
    acc = tl.where(triu_mask, acc, 0.0)
    acc = acc * bias[None, :]

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M = x.shape[0]
        K = self.in_features
        N = self.out_features
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = max(16, triton.next_power_of_2(K))

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_matmul_mul_kernel[grid](
            x, self.weight, self.bias, out,
            M, K, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
