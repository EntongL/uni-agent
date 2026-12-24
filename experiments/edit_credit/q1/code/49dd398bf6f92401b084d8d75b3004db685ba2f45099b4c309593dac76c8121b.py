import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(X, B, Out,
                     IN_FEATURES,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < IN_FEATURES
    x = tl.load(X + row * IN_FEATURES + offs, mask=mask, other=0.0)
    # torch.any over the row -> bool (True if any element != 0)
    any_val = tl.sum(tl.where(x != 0, 1.0, 0.0), axis=0) > 0.0
    # bias add in float32 (1.0 + bias is exact)
    b = tl.load(B + 0)
    val = any_val.to(tl.float32) + b
    # GELU (erf form) to match nn.GELU, computed in float64 for precision
    vd = val.to(tl.float64)
    gd = 0.5 * vd * (1.0 + tl.erf(vd * 0.7071067811865476))
    tl.store(Out + row, gd.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        batch_size = x.shape[0]
        out = torch.empty((batch_size, 1), dtype=torch.float32, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(self.in_features)
        _any_gelu_kernel[(batch_size,)](
            x, self.bias, out,
            self.in_features,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
