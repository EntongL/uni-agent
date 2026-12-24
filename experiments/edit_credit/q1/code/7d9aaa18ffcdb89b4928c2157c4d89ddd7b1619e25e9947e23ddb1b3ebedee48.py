import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_min_kernel(x_ptr, w_ptr, out_ptr,
                       M, K,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    acc = tl.full((BM, BN), float("inf"), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_kk = k0 + offs_k
        k_mask = offs_kk < K
        x_ptrs = x_ptr + (offs_m[:, None] * K) + offs_kk[None, :]
        w_ptrs = w_ptr + (offs_kk[:, None] * BN) + offs_n[None, :]
        x = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=k_mask[:, None], other=0.0)
        c = tl.dot(x, w)
        acc = tl.minimum(acc, c)

    acc = tl.min(acc, axis=1)
    out_ptrs = out_ptr + offs_m
    tl.store(out_ptrs, acc, mask=m_mask)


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
        BN = triton.next_power_of_2(max(1, N))
        BK = triton.next_power_of_2(max(1, min(32, K)))
        _matmul_min_kernel[(triton.cdiv(M, BM),)](
            x, w, out, M, K, BM=BM, BN=BN, BK=BK
        )
        return out
