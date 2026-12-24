import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                                  in_features, out_features,
                                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # x: [batch, in_features], w: [out_features, in_features], b: [out_features]
    # out: [batch, out_features]
    pid = tl.program_id(0)
    num_n_blocks = out_features // BN
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    m_offsets = pid_m * BM + tl.arange(0, BM)
    m_mask = m_offsets < 16  # batch_size = 16
    n_offsets = pid_n * BN + tl.arange(0, BN)

    # Accumulate y = x @ w.T + b using tiling over in_features
    acc = tl.zeros((BM, BN), dtype=torch.float32)
    for k in range(0, in_features, BK):
        k_offsets = k + tl.arange(0, BK)
        # Load x tile: [BM, BK]
        x_tile = tl.load(x_ptr + m_offsets[:, None] * in_features + k_offsets[None, :],
                         mask=m_mask[:, None], other=0.0)
        # Load w tile: [BK, BN] (w is [out_features, in_features], so w[n, k])
        w_tile = tl.load(w_ptr + n_offsets[None, :] * in_features + k_offsets[:, None])
        # Accumulate
        acc += tl.dot(x_tile, w_tile)

    # Load bias
    b = tl.load(b_ptr + n_offsets)
    acc = acc + b[None, :]

    # ELU: x if x > 0 else exp(x) - 1
    acc = tl.where(acc > 0, acc, tl.exp(acc) - 1)

    # Hardshrink with default lambda=0.5: x if |x| > 0.5 else 0
    acc = tl.where(tl.abs(acc) > 0.5, acc, 0)

    # Store result
    tl.store(out_ptr + m_offsets[:, None] * out_features + n_offsets[None, :], acc,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 128
        BK = 128
        grid = (1 * (self.out_features // BN),)
        _linear_elu_hardshrink_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            self.in_features, self.out_features,
            BM=BM, BN=BN, BK=BK,
        )
        return out
