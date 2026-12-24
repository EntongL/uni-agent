import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(x_ptr, bias_ptr, out_ptr,
                     in_features,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)

    # any(x, dim=1): OR-reduce over in_features via max of nonzero indicator
    any_val = tl.zeros((), dtype=tl.int32)
    for start in range(0, in_features, BLOCK_SIZE):
        mask = (start + offs) < in_features
        v = tl.load(x_ptr + row * in_features + start + offs, mask=mask)
        any_val = tl.maximum(any_val, tl.max((v != 0).to(tl.int32)))

    # gelu(x + bias), default GELU uses erf. Compute in float32 to match
    # torch's reference (which also runs in fp32 on this device).
    b = tl.load(bias_ptr).to(tl.float32)
    val = any_val.to(tl.float32) + b
    z = val * 0.70710678118654752440084436210484903928
    out = 0.5 * (1.0 + tl.math.erf(z)) * val

    tl.store(out_ptr + row, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        n_rows = x.shape[0]
        in_features = x.shape[1]
        out = torch.empty((n_rows, 1), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 1024
        _any_gelu_kernel[(n_rows,)](
            x, self.bias, out, in_features,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
