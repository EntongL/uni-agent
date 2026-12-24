import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_expm1_kernel(Hp, Op, total, BLOCK_SIZE: tl.constexpr):
    # Elementwise fused SiLU + expm1, fp32:
    #   out = expm1( silu(h) ) = exp( h * sigmoid(h) ) - 1
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    h = tl.load(Hp + offs, mask=mask, other=0.0)
    z = tl.sigmoid(h)
    s = h * z
    y = tl.exp(s) - 1.0
    tl.store(Op + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        # Linear layer via torch's own GEMM (proven path on this backend).
        h = torch.nn.functional.linear(x, self.linear.weight, self.linear.bias)
        h = h.contiguous()
        out = torch.empty_like(h)
        total = h.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _silu_expm1_kernel[grid](h, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
