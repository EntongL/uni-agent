import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(X, SET, OUT,
                     M, N, K,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    x = tl.abs(x)

    found = tl.zeros((BM, BN), dtype=tl.int8)

    for kb in range(0, K, BK):
        offs_k = kb + tl.arange(0, BK)
        k_mask = offs_k < K
        s_ptrs = SET + offs_k
        s = tl.load(s_ptrs, mask=k_mask, other=0.0)
        eq = (x[:, None, :] == s[None, None, :])
        found = found + tl.max(tl.cast(eq, tl.int8), 2)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, found > 0, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        K = self.isin_input.shape[0]
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)

        BM = 16
        BN = 32
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _abs_isin_kernel[grid](x, self.isin_input, out, M, N, K,
                               BM=BM, BN=BN, BK=BK)
        return out
