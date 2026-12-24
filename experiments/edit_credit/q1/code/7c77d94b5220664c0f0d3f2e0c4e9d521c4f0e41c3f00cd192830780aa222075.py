import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_minrow_kernel(x_ptr, w_ptr, out_ptr,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = x_ptr + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = w_ptr + (offs_k[:, None] * N) + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK * N

    row_min = tl.min(acc, axis=1)
    out_ptrs = out_ptr + offs_m
    tl.store(out_ptrs, row_min, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M = x.shape[0]
        K = self.in_features
        N = self.out_features
        x = x.contiguous()
        w = self.weight.contiguous()
        out = torch.empty((M,), dtype=torch.float32, device=x.device)
        BM = 16
        BN = 32
        BK = 16
        _gemm_minrow_kernel[(triton.cdiv(M, BM),)](
            x, w, out, M, N, K, BM=BM, BN=BN, BK=BK
        )
        return out
