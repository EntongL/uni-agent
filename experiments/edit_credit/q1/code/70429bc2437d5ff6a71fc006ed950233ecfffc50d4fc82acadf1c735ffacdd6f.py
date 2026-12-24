import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_addmm_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                       M, N, K,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_idx = m_start + tl.arange(0, BM)
    n_idx = n_start + tl.arange(0, BN)
    m_mask = m_idx < M
    n_mask = n_idx < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, K, BK):
        k_idx = k_start + tl.arange(0, BK)
        k_mask = k_idx < K
        # load x tile: (BM, BK), apply exp
        x_tile = tl.load(x_ptr + m_idx[:, None] * K + k_idx[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        x_tile = tl.exp(x_tile)
        # load weight tile: (BK, BN)
        w_tile = tl.load(weight_ptr + k_idx[:, None] * N + n_idx[None, :],
                         mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(x_tile, w_tile)

    # add bias
    bias = tl.load(bias_ptr + n_idx, mask=n_mask, other=0.0)
    acc += bias[None, :]

    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptr + m_idx[:, None] * N + n_idx[None, :], acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, weight_shape, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], self.weight.shape[1]),
                          device=x.device, dtype=torch.float32)
        M = x.shape[0]
        N = self.weight.shape[1]
        K = self.weight.shape[0]
        BM = 16
        BN = 16
        BK = 16
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN)
        _exp_addmm_kernel[grid](x, self.weight, self.bias, out,
                                M, N, K, BM=BM, BN=BN, BK=BK)
        return out
