import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    batch, in_features, out_features,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    m_mask = offs_m < batch
    n_mask = offs_n < out_features

    # x is [batch, in_features], w is [out_features, in_features]
    # out[m, n] = sum_k x[m, k] * w[n, k] + bias[n]
    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, in_features):
        offs_k = k0 + tl.arange(0, 1)
        x_tile = tl.load(x_ptr + offs_m[:, None] * in_features + offs_k[None, :],
                         mask=m_mask[:, None], other=0.0)
        w_tile = tl.load(w_ptr + offs_n[None, :] * in_features + offs_k[:, None],
                         mask=n_mask[None, :], other=0.0)
        acc += x_tile * w_tile

    bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    out_offs = offs_m[:, None] * out_features + offs_n[None, :]
    tl.store(out_ptr + out_offs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=x.dtype)
        batch = x.shape[0]
        BM = 32
        BN = 32
        grid = ((batch + BM - 1) // BM, (self.out_features + BN - 1) // BN)
        _linear_kernel[grid](
            x, self.linear.weight, self.bias, out,
            batch, self.in_features, self.out_features,
            BM=BM, BN=BN,
        )
        return out
