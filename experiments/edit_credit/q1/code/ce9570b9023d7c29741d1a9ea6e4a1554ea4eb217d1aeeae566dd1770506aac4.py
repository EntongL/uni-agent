import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_ne_kernel(A_ptr, B_ptr, C_ptr, bias_ptr, out_ptr,
                       Bsz, M, N, K,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    b = tl.program_id(0)
    pi = tl.program_id(1)
    pj = tl.program_id(2)

    offs_i = pi * BM + tl.arange(0, BM)
    offs_j = pj * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    A_base = A_ptr + b * M * K
    A_ptrs = A_base + offs_i[:, None] * K + offs_k[None, :]
    a = tl.load(A_ptrs)  # [BM, BK]

    B_base = B_ptr + b * K * N
    B_ptrs = B_base + offs_k[:, None] * N + offs_j[None, :]
    bmat = tl.load(B_ptrs)  # [BK, BN]

    acc = tl.dot(a, bmat)  # [BM, BN]

    bias_ptrs = bias_ptr + (b * M + offs_i[:, None]) * N + offs_j[None, :]
    bias = tl.load(bias_ptrs)  # [BM, BN]

    c_ptrs = C_ptr + (b * M + offs_i[:, None]) * N + offs_j[None, :]
    c = tl.load(c_ptrs)  # [BM, BN]

    x = bias + acc
    res = (x != c)

    out_ptrs = out_ptr + (b * M + offs_i[:, None]) * N + offs_j[None, :]
    tl.store(out_ptrs, res)


class ModelNew(nn.Module):
    def __init__(self, batch_size, M, N, K, bias_shape):
        super().__init__()
        self.batch_size = batch_size
        self.M = M
        self.N = N
        self.K = K
        self.bias = nn.Parameter(torch.randn(batch_size, M, N))

    def forward(self, A, B, C):
        Bsz, M, K = A.shape
        N = B.shape[-1]
        out = torch.empty((Bsz, M, N), dtype=torch.bool, device=A.device)
        BM = M
        BN = N
        BK = K
        grid = (Bsz, M // BM, N // BN)
        _baddbmm_ne_kernel[grid](A, B, C, self.bias, out,
                                 Bsz, M, N, K,
                                 BM=BM, BN=BN, BK=BK)
        return out
