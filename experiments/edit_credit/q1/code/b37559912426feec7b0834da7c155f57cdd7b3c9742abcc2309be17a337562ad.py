import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_sigmoid_sigmoid_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                                   M, N, K,
                                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_offsets = m_start + tl.arange(0, BM)
    n_offsets = n_start + tl.arange(0, BN)
    m_mask = m_offsets < M
    n_mask = n_offsets < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, K, BK):
        k_offsets = k_start + tl.arange(0, BK)
        k_mask = k_offsets < K
        x_tile = tl.load(x_ptr + m_offsets[:, None] * K + k_offsets[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # w is stored as (N, K) for nn.Linear (out_features, in_features)
        w_tile = tl.load(w_ptr + n_offsets[:, None] * K + k_offsets[None, :],
                         mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    bias = tl.load(b_ptr + n_offsets, mask=n_mask, other=0.0)
    result = acc + bias[None, :]
    # double sigmoid
    result = tl.sigmoid(result)
    result = tl.sigmoid(result)

    out_offsets = m_offsets[:, None] * N + n_offsets[None, :]
    tl.store(out_ptr + out_offsets, result,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 32
        BN = 64
        BK = 32
        grid = (tl.cdiv(M, BM) * tl.cdiv(N, BN),)
        _linear_sigmoid_sigmoid_kernel[grid](
            x, weight, bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
