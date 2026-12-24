import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_matmul_kernel(x_ptr, other_ptr, w_ptr, out_ptr,
                         M, N, K,
                         BM: tl.constexpr, BN: tl.constexpr,
                         OTHER_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    # Load the full other set once.
    offs_o = tl.arange(0, OTHER_N)
    o_mask = offs_o < OTHER_N
    other = tl.load(other_ptr + offs_o, mask=o_mask, other=0.0)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K):
        a = tl.load(x_ptr + offs_m * K + k0, mask=m_mask, other=0.0)
        # isin: is a (scalar per row) in the other set?
        match = (other[None, :] == a[:, None])
        isin_val = tl.max(tl.where(match, 1.0, 0.0), axis=1)  # (BM,)
        b = tl.load(w_ptr + k0 * N + offs_n, mask=n_mask, other=0.0)  # (BN,)
        acc += isin_val[:, None] * b[None, :]

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_size))
        self.matmul_weight = nn.Parameter(torch.randn(matmul_size))
        self._other_n = int(other_size[0]) if isinstance(other_size, (tuple, list)) else int(other_size)

    def forward(self, x):
        x = x.contiguous()
        w = self.matmul_weight.contiguous()
        M, K = x.shape
        N = w.shape[1]
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BM = 32
        BN = 64
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN)
        _isin_matmul_kernel[grid](
            x, self.other, w, out, M, N, K,
            BM=BM, BN=BN, OTHER_N=self._other_n,
            num_warps=4,
        )
        return out
