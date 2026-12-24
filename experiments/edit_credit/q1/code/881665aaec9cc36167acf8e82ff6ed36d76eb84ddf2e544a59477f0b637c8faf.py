import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_rowmin_kernel(x_ptr, w_ptr, out_ptr,
                          M, K, N,
                          BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    m_mask = offs_m < M

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptr + offs_k[:, None] * N + offs_n[None, :])
        acc = tl.dot(a, b, acc)

    # reduce over the out_features (n) axis -> per-row min
    rowmin = tl.min(acc, axis=1)

    tl.store(out_ptr + offs_m, rowmin, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        N = self.out_features
        K = self.in_features
        x2 = x.reshape(-1, K)
        M = x2.shape[0]
        BM = 16
        BK = triton.next_power_of_2(K)
        BN = triton.next_power_of_2(N)
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        _matmul_rowmin_kernel[(M // BM,)](
            x2, self.weight, out,
            M, K, N,
            BM=BM, BK=BK, BN=BN,
        )
        return out.reshape(x.shape[:-1])
