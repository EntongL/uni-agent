import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_expm1_kernel(
    lin_ptr, out_ptr,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    z = tl.load(lin_ptr + offs, mask=mask)
    s = tl.sigmoid(z)
    z = z * s
    r = tl.exp(z) - 1.0
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        # fp32 Linear (identical numerics to reference), keep 1-D.
        lin = torch.nn.functional.linear(x, self.linear.weight, self.linear.bias)
        out = torch.empty_like(lin)
        numel = lin.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _silu_expm1_kernel[grid](lin, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
