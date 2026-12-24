import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_matmul_mul_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                             M, N, K,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_offs = m_start + tl.arange(0, BM)
    n_offs = n_start + tl.arange(0, BN)

    m_mask = m_offs < M
    n_mask = n_offs < N

    # load x tile: [BM, BK]
    x_tile = tl.load(x_ptr + m_offs[:, None] * K + tl.arange(0, BK)[None, :],
                     mask=m_mask[:, None], other=0.0)

    # weight is [N, K], we need weight.T -> [K, N]
    # load weight tile: [BK, BN]
    w_tile = tl.load(weight_ptr + n_offs[None, :] * K + tl.arange(0, BK)[:, None],
                     mask=n_mask[None, :], other=0.0)

    # matmul: [BM, BK] x [BK, BN] -> [BM, BN]
    result = tl.dot(x_tile, w_tile)

    # apply triu: zero out lower triangle (global indices)
    triu_mask = m_offs[:, None] <= n_offs[None, :]
    result = tl.where(triu_mask, result, 0.0)

    # load bias: [BN]
    bias = tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0)
    result = result * bias[None, :]

    # store
    out_ptrs = out_ptr + m_offs[:, None] * N + n_offs[None, :]
    tl.store(out_ptrs, result, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=x.dtype)
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        BM = 16
        BN = 64
        BK = 3
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN)
        _triu_matmul_mul_kernel[grid](
            x, self.weight, self.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
