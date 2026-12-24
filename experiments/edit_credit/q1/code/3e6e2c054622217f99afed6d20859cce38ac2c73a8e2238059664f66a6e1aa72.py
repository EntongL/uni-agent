import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x, weight, bias, out):
    # weight is [64, 64] (out_features, in_features)
    # out = expm1(silu(x @ weight.T + bias))
    # x is [128, 64], weight is [64, 64], out is [128, 64]
    # result[i, j] = sum_k x[i, k] * weight[j, k]
    # Load x as [128, 64] and weight as [64, 64]
    # We need x @ weight.T, so we load weight transposed: [64, 64] -> [in, out]
    rm = tl.arange(0, 128)
    rk = tl.arange(0, 64)
    rn = tl.arange(0, 64)

    # x_val: [128, 64] - x[i, k]
    x_val = tl.load(x + rm[:, None] * 64 + rk[None, :])
    # wt_val: [64, 64] - weight.T[k, j] = weight[j, k]
    wt_val = tl.load(weight + rn[None, :] * 64 + rk[:, None])  # [64, 64] = weight.T

    acc = tl.dot(x_val, wt_val)

    b_val = tl.load(bias + rn)
    result = acc + b_val[None, :]
    silu_val = result / (1 + tl.exp(-result))
    out_val = tl.exp(silu_val) - 1
    tl.store(out + rm[:, None] * 64 + rn[None, :], out_val)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        out = torch.empty_like(x)
        _fused_kernel[(1,)](x, self.linear.weight, self.linear.bias, out)
        return out
