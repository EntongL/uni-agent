import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_matmul_mul_kernel(X, W, B, OUT,
                            M, N, K,
                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                            BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # mask row bounds (batch)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        koff = k + offs_k
        k_mask = koff < K
        # X: (M, K)
        x_ptrs = X + offs_m[:, None] * K + koff[None, :]
        x_mask = (m_mask[:, None] & k_mask[None, :])
        a = tl.load(x_ptrs, mask=x_mask, other=0.0)
        # W: (N, K)
        w_ptrs = W + offs_n[:, None] * K + koff[None, :]
        w_mask = (n_mask[:, None] & k_mask[None, :])
        b = tl.load(w_ptrs, mask=w_mask, other=0.0)
        acc += tl.dot(a, tl.trans(b))

    # triu: keep where col >= row (N-index >= M-index), else 0
    triu_mask = (offs_n[None, :] >= offs_m[:, None]) & (m_mask[:, None] & n_mask[None, :])
    acc = tl.where(triu_mask, acc, 0.0)

    # multiply by bias (N-index)
    bval = tl.load(B + offs_n, mask=n_mask, other=0.0)
    out = acc * bval[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out, mask=m_mask[:, None] & n_mask[None, :])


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
        N = self.out_features
        K = self.in_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = max(16, K)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_matmul_mul_kernel[grid](x, self.weight, self.bias, out,
                                      M, N, K,
                                      BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                                      BLOCK_K=BLOCK_K)
        return out
