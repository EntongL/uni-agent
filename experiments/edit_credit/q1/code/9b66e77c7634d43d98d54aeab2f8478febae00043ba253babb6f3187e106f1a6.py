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
    # Process one row at a time to avoid large 2D operations
    i = tl.program_id(0)
    # x_row[i, k] for k in [0, 64)
    rk = tl.arange(0, 64)
    x_row = tl.load(x + i * 64 + rk)  # [64]
    # For each output j, compute sum_k x_row[k] * weight[j, k]
    for j in range(0, 64):
        w_row = tl.load(weight + j * 64 + rk)  # [64]
        dot_val = tl.sum(x_row * w_row)
        b_val = tl.load(bias + j)
        result = dot_val + b_val
        silu_val = result * tl.sigmoid(result)
        out_val = tl.exp(silu_val) - 1
        tl.store(out + i * 64 + j, out_val)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        out = torch.empty_like(x)
        _fused_kernel[(x.shape[0],)](x, self.linear.weight, self.linear.bias, out)
        return out
