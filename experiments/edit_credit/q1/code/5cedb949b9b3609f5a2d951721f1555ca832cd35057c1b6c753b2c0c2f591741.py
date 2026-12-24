import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_min_kernel(A, B, C, M, N, K,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N
    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK * N

    # reduce over the column tile (axis=1) -> per-row partial min
    partial = tl.min(acc, axis=1)

    c_ptrs = C + offs_m * N + pid_n * BN
    tl.atomic_min(c_ptrs, partial, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(in_features, out_features))

    def forward(self, x):
        x = x.contiguous()
        weight = self.weight.contiguous()
        M, K = x.shape
        N = self.out_features

        # full-power-of-two block sizes (>=64) so each tl.dot tile is valid
        BM = 1 << (M - 1).bit_length()
        BN = 1 << (N - 1).bit_length()
        BK = 1 << (K - 1).bit_length()

        INF = torch.finfo(x.dtype).max
        out = torch.full((M,), INF, dtype=x.dtype, device=x.device)

        grid = (M // BM, N // BN)
        _matmul_min_kernel[grid](x, weight, out, M, N, K, BM=BM, BN=BN, BK=BK)

        return out
