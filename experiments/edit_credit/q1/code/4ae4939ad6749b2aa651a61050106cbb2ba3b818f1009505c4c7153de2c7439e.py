import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_matmul_kernel(x_ptr, other_ptr, w_ptr, out_ptr,
                         M, N, K,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                         OTHER_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # isin: element of x in other set
        o = tl.load(other_ptr + offs_k, mask=k_mask, other=-1.0)
        isin = tl.minimum(a - o, o - a) == 0
        a_masked = tl.where(isin[None, :], 1.0, 0.0)
        b = tl.load(w_ptr + offs_k[:, None] * N + offs_n[None, :],
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(a_masked, b)

    out = acc
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_size))
        self.matmul_weight = nn.Parameter(torch.randn(matmul_size))
        self._other_list = list(other_size) if isinstance(other_size, (tuple, list)) else [other_size]

    def forward(self, x):
        x = x.contiguous()
        w = self.matmul_weight.contiguous()
        M, K = x.shape
        N = w.shape[1]
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BM = 32
        BN = 64
        BK = 32
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN)
        _isin_matmul_kernel[grid](
            x, self.other, w, out, M, N, K,
            BM=BM, BN=BN, BK=BK, OTHER_N=self._other_list[0],
            num_warps=4,
        )
        return out
