import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_min_kernel(x_ptr, w_ptr, out_ptr,
                   M, K, N,
                   BLOCK_M: tl.constexpr,
                   BLOCK_N: tl.constexpr,
                   BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M

    # a[m, k] = x[m, k]
    a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    # b[k, n] = weight[k, n]
    b_ptrs = w_ptr + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * N

    # C[m, n] = acc; reference returns x @ weight then torch.min(dim=1)[0]
    tl.store(out_ptr + offs_m, tl.min(acc, axis=1), mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features))

    def forward(self, x):
        M, K = x.shape[0], x.shape[1]
        N = self.weight.shape[1]
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M),)
        _mm_min_kernel[grid](x, self.weight, out, M, K, N,
                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
