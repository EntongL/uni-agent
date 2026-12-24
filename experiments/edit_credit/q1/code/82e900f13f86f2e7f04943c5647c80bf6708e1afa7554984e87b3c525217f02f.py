import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(x_ptr, bias_ptr, out_ptr, in_features, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    row = x_ptr + b * in_features
    any_val = tl.zeros((), dtype=tl.int32)
    for off in range(0, in_features, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < in_features
        vals = tl.load(row + idx, mask=mask, other=0)
        block_any = tl.max(tl.where(vals != 0, 1, 0))
        any_val = tl.maximum(any_val, block_any)
    any_float = tl.where(any_val != 0, 1.0, 0.0)
    bval = tl.load(bias_ptr)
    z = any_float + bval
    # GELU tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    sqrt_2_over_pi = 0.7978845608028654
    inner = sqrt_2_over_pi * (z + 0.044715 * z * z * z)
    result = 0.5 * z * (1.0 + tl.math.tanh(inner))
    tl.store(out_ptr + b, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        batch = x.shape[0]
        out = torch.empty((batch, 1), device=x.device, dtype=torch.float32)
        _any_gelu_kernel[(batch,)](
            x, self.bias, out, self.in_features,
            BLOCK=1024,
        )
        return out
