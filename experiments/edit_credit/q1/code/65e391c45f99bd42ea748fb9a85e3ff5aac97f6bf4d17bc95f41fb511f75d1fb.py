import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x, weight, bias, out, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    # weight is [64, 64]; out = expm1(silu(x @ weight^T + bias))
    # each program handles BLOCK_M rows, full 64 columns
    pid = tl.program_id(0)
    rm = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    x_mask = rm < 128

    rn = tl.arange(0, 64)
    acc = tl.zeros((BLOCK_M, 64), dtype=x.dtype)
    for k in range(0, 64, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)
        x_val = tl.load(x + rm[:, None] * 64 + rk[None, :], mask=x_mask[:, None], other=0)
        w_val = tl.load(weight + rn[None, :] * 64 + rk[:, None])  # [BLOCK_K, 64]
        acc += tl.trans(x_val) * w_val

    b_val = tl.load(bias + rn)
    result = acc + b_val[None, :]
    silu_val = result * tl.sigmoid(result)
    out_val = tl.exp(silu_val - 1)
    tl.store(out + rm[:, None] * 64 + rn[None, :], out_val, mask=x_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        out = torch.empty_like(x)
        _fused_kernel[(x.shape[0] // 32,)](x, self.linear.weight, self.linear.bias, out, BLOCK_M=32, BLOCK_K=16)
        return out
