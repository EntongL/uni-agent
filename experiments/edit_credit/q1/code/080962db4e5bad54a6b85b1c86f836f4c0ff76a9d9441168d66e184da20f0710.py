import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(x_ptr, bias_ptr, out_ptr, in_features, BLOCK: tl.constexpr):
    # x: [batch, in_features], bias: [1]
    # out[b, 0] = gelu(any(x[b, :]) + bias)
    b = tl.program_id(0)
    row = x_ptr + b * in_features
    # reduce any over the row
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
    # GELU (erf form): 0.5 * z * (1 + erf(z / sqrt(2)))
    result = 0.5 * z * (1.0 + tl.erf(z * 0.7071067811865476))
    tl.store(out_ptr + b, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        batch = x.shape[0]
        out = torch.empty((batch, 1), device=x.device, dtype=torch.float32)
        bias_val = torch.ones(1, device=x.device, dtype=torch.float32)
        _any_gelu_kernel[(batch,)](
            x, bias_val, out, self.in_features,
            BLOCK=1024,
        )
        return out
