import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sub_mm_kernel(A, B, S, Out, M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_m[:, None] * K + offs_k[None, :]
    s_ptrs = S + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=m_mask[:, None], other=0.0)
        s = tl.load(s_ptrs, mask=n_mask[None, :], other=0.0)
        diff = a - b
        acc += tl.dot(diff, s)
        a_ptrs += BK
        b_ptrs += BK
        s_ptrs += BK * N

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, matrix_a_shape, matrix_b_shape, scalar_shape):
        super().__init__()
        self.scalar = nn.Parameter(torch.randn(scalar_shape))

    def forward(self, matrix_a, matrix_b):
        out = torch.empty((matrix_a.shape[0], self.scalar.shape[1]),
                          device=matrix_a.device, dtype=torch.float32)
        M = matrix_a.shape[0]
        N = self.scalar.shape[1]
        K = matrix_a.shape[1]
        grid = (M, N)
        _sub_mm_kernel[grid](
            matrix_a, matrix_b, self.scalar, out, M, N, K,
            BM=128, BN=128, BK=32,
        )
        return out
