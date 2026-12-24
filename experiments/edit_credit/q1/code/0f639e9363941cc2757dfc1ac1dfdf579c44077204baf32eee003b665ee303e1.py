import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_lt_kernel(x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
                       in_features, out_features,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_off = pid_m * BM + tl.arange(0, BM)
    n_off = pid_n * BN + tl.arange(0, BN)
    m_mask = m_off < 128  # batch_size

    # accumulate x @ W^T ; W is (out_features, in_features) row-major
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, in_features, BK):
        k_off = k + tl.arange(0, BK)
        x_tile = tl.load(x_ptr + m_off[:, None] * in_features + k_off[None, :],
                         mask=m_mask[:, None], other=0.0)
        # W[n, k]
        w_tile = tl.load(w_ptr + n_off[:, None] * in_features + k_off[None, :],
                         mask=(n_off < out_features)[:, None], other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    # bias from linear (out_features,)
    lin_bias = tl.load(b_ptr + n_off, mask=(n_off < out_features), other=0.0)
    result = acc + lin_bias[None, :]

    # elementwise lt with model bias (out_features,)
    model_bias = tl.load(bias_ptr + n_off, mask=(n_off < out_features), other=0.0)
    out = result < model_bias[None, :]

    out_off = m_off[:, None] * out_features + n_off[None, :]
    tl.store(out_ptr + out_off, out,
             mask=m_mask[:, None] & (n_off < out_features)[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_features),
                          dtype=torch.bool, device=x.device)
        BM, BN, BK = 64, 64, 64
        grid = (x.shape[0] // BM, self.out_features // BN)
        _linear_lt_kernel[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            self.in_features, self.out_features,
            BM=BM, BN=BN, BK=BK,
        )
        return out
