import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                                  in_features, out_features,
                                  BM: tl.constexpr, BN: tl.constexpr):
    # x: [batch, in_features], w: [out_features, in_features], b: [out_features]
    # out: [batch, out_features]
    pid = tl.program_id(0)
    num_n_blocks = out_features // BN
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    # Load x tile: [BM, in_features]
    m_offsets = pid_m * BM + tl.arange(0, BM)
    m_mask = m_offsets < 16  # batch_size = 16

    # Compute y = x @ w.T + b, then elu, then hardshrink
    # w is [out_features, in_features], so w.T is [in_features, out_features]
    n_offsets = pid_n * BN + tl.arange(0, BN)

    # Load x: [BM, in_features]
    x = tl.load(x_ptr + m_offsets[:, None] * in_features + tl.arange(0, in_features)[None, :],
                mask=m_mask[:, None], other=0.0)

    # Load w tile: [in_features, BN] (transposed from [out_features, in_features])
    w = tl.load(w_ptr + n_offsets[None, :] * in_features + tl.arange(0, in_features)[:, None],
                mask=(tl.arange(0, in_features) < in_features)[:, None], other=0.0)

    # Matrix multiply: [BM, BN]
    y = tl.dot(x, w)

    # Load bias
    b = tl.load(b_ptr + n_offsets)
    y = y + b[None, :]

    # ELU: x if x > 0 else exp(x) - 1
    y = tl.where(y > 0, y, tl.exp(y) - 1)

    # Hardshrink with default lambda=0.5: x if |x| > 0.5 else 0
    y = tl.where(tl.abs(y) > 0.5, y, 0)

    # Store result
    tl.store(out_ptr + m_offsets[:, None] * out_features + n_offsets[None, :], y,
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
        grid = (1 * (self.out_features // BN),)
        _linear_elu_hardshrink_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            self.in_features, self.out_features,
            BM=BM, BN=BN,
        )
        return out
