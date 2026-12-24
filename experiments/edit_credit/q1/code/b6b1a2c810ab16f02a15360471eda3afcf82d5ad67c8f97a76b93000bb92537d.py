import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _silu_expm1_kernel(LIN, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    y = tl.load(LIN + offs, mask=mask).to(tl.float32)
    # silu: y * sigmoid(y) = y / (1 + exp(-y))
    e = tl.exp(-y)
    silu = y / (1.0 + e)
    # expm1: exp(x) - 1
    res = tl.exp(silu) - 1.0
    tl.store(OUT + offs, res.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        lin = F.linear(x, self.linear.weight, self.linear.bias).contiguous()
        out = torch.empty_like(lin)
        total = lin.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _silu_expm1_kernel[grid](lin, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
