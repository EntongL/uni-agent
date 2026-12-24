import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_mm_kernel(x_ptr, m1_ptr, m2_ptr, out_ptr,
                    M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_offs = k0 + offs_k
        k_mask = k_offs < K
        a = tl.load(x_ptr + (offs_m[:, None] * K) + k_offs[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(m1_ptr + (offs_m[:, None] * K) + k_offs[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        a = tl.minimum(a, b)
        c = tl.load(m2_ptr + (k_offs[:, None] * N) + offs_n[None, :],
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(a, c)

    out_offs = (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptr + out_offs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, matrix1_shape, matrix2_shape):
        super().__init__()
        self.matrix1 = nn.Parameter(torch.randn(matrix1_shape))
        self.matrix2 = nn.Parameter(torch.randn(matrix2_shape))

    def forward(self, x):
        x = x.contiguous()
        m1 = self.matrix1.contiguous()
        m2 = self.matrix2.contiguous()
        M, K = x.shape
        N = m2.shape[1]
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BM, BN, BK = 64, 32, 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _min_mm_kernel[grid](x, m1, m2, out, M, N, K,
                             BM=BM, BN=BN, BK=BK)
        return out
