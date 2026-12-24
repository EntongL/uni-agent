import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_reduce_gelu_kernel(X, Bias, Out,
                            in_features,
                            BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * in_features

    any_nonzero = tl.zeros((), dtype=tl.int64)
    for start in tl.range(0, in_features, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < in_features
        vals = tl.load(base + offs, mask=mask, other=0.0)
        nz = (vals != 0.0).to(tl.int64)
        any_nonzero += tl.sum(nz, axis=0)

    any_val = tl.where(any_nonzero > 0, 1.0, 0.0)
    b = tl.load(Bias)
    x = any_val + b

    # GELU (erf): 0.5 * x * (1 + erf(x / sqrt(2)))
    out = 0.5 * x * (1.0 + tl.math.erf(x * 0.70710678118654752440))
    tl.store(Out + row, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))
        self.in_features = in_features

    def forward(self, x):
        B = x.shape[0]
        out = torch.empty((B, 1), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        _any_reduce_gelu_kernel[(B,)](
            x, self.bias, out,
            self.in_features,
            BLOCK=BLOCK,
        )
        return out
