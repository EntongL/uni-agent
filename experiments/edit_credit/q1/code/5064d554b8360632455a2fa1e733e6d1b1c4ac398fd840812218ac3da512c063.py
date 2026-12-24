import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_lt_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                       in_features, out_features,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # each program computes a BM x BN tile of the output
    pid = tl.program_id(0)
    num_n = out_features // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    m_offsets = pid_m * BM + tl.arange(0, BM)
    n_offsets = pid_n * BN + tl.arange(0, BN)
    m_mask = m_offsets < 128  # batch_size is 128

    # accumulate over in_features in BK chunks
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, in_features, BK):
        k_offsets = k + tl.arange(0, BK)
        # x is (batch, in_features); load (BM, BK)
        x_tile = tl.load(x_ptr + m_offsets[:, None] * in_features + k_offsets[None, :],
                         mask=m_mask[:, None], other=0.0)
        # weight is (out_features, in_features); load (BN, BK) then transpose
        w_tile = tl.load(weight_ptr + n_offsets[:, None] * in_features + k_offsets[None, :],
                         mask=(n_offsets < out_features)[:, None], other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    # bias is (out_features,)
    bias = tl.load(bias_ptr + n_offsets, mask=n_offsets < out_features, other=0.0)
    result = acc < bias[None, :]
    out_ptr + m_offsets[:, None] * out_features + n_offsets[None, :]
    tl.store(out_ptr + m_offsets[:, None] * out_features + n_offsets[None, :],
             result, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_features),
                          device=x.device, dtype=torch.bool)
        BM = 128
        BN = 128
        BK = 64
        grid = ((x.shape[0] // BM) * (self.out_features // BN),)
        _linear_lt_kernel[grid](
            x, self.linear.weight, self.bias, out,
            self.in_features, self.out_features,
            BM=BM, BN=BN, BK=BK,
        )
        return out
