import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_relu_inplace_kernel(X, total, BLOCK_SIZE: tl.constexpr):
    # X is the contiguous nn.Linear output [B, N]; transform in place:
    #   y = ReLU(GELU(x))   where GELU is the tanh approximation (F.gelu default).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < total
    x = tl.load(X + offs, mask=m).to(tl.float32)

    c0 = 0.7978845608028654
    c1 = 0.044715
    t = c0 * (x + c1 * x * x * x)
    e = tl.exp(-2.0 * t * t)
    th = (1.0 - e) / (1.0 + e)
    g = 0.5 * x * (1.0 + th)          # GELU
    y = tl.maximum(g, 0.0)            # ReLU
    tl.store(X + offs, y.to(X.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        y = self.linear(x)                      # contiguous [B, N]; weights/bias identical to reference
        total = y.numel()
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _gelu_relu_inplace_kernel[grid](y, total, BLOCK_SIZE=BLOCK)
        return y
