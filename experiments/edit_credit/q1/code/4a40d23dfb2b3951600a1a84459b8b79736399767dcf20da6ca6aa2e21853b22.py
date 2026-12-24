import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x, weight, bias, out):
    # weight is [64, 64]; out = expm1(silu(x @ weight^T + bias))
    # each program handles all 128 rows, full 64 columns
    # x is [128, 64], weight is [64, 64], out is [128, 64]
    # compute x @ weight^T: load x [128, 64] and weight^T [64, 64]
    rm = tl.arange(0, 128)
    rk = tl.arange(0, 64)
    rn = tl.arange(0, 64)

    x_val = tl.load(x + rm[:, None] * 64 + rk[None, :])  # [128, 64]
    w_val = tl.load(weight + rn[:, None] * 64 + rk[None, :])  # [64, 64]
    # result[i, j] = sum_k x[i, k] * weight[j, k]
    acc = tl.dot(x_val, tl.trans(w_val))

    b_val = tl.load(bias + rn)
    result = acc + b_val[None, :]
    silu_val = result * tl.sigmoid(result)
    out_val = tl.exp(silu_val - 1)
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
