import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_matmul_kernel(X, OTHER, W, OUT,
                         M, N, K,
                         BLOCK_M: tl.constexpr,
                         BLOCK_N: tl.constexpr,
                         BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        x = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        o = tl.load(OTHER + offs_k, mask=k_mask, other=-1.0)
        mask = x == o[None, :]
        xv = tl.where(mask, 1.0, 0.0)
        w = tl.load(W + offs_k[:, None] * N + offs_n[None, :],
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(xv, w)

    out = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_size))
        self.matmul_weight = nn.Parameter(torch.randn(matmul_size))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], self.matmul_weight.shape[1]),
                          dtype=torch.float32, device=x.device)
        M = x.shape[0]
        N = self.matmul_weight.shape[1]
        K = x.shape[1]
        grid = (triton.cdiv(M, 32) * triton.cdiv(N, 32),)
        _isin_matmul_kernel[grid](x, self.other, self.matmul_weight, out,
                                  M, N, K,
                                  BLOCK_M=32, BLOCK_N=32, BLOCK_K=32)
        return out
