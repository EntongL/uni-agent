import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(X, BIAS, OUT,
                     in_features,
                     BLOCK: tl.constexpr):
    row = tl.program_id(0)
    xbase = X + row * in_features
    acc = tl.zeros((), dtype=tl.float32)
    for start in range(0, in_features, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < in_features
        v = tl.load(xbase + offs, mask=mask, other=0.0)
        acc += tl.max(tl.where(v != 0, 1.0, 0.0))
    b = tl.load(BIAS).to(tl.float32)
    z = acc.to(tl.float32) + b
    # GELU (erf): 0.5 * z * (1 + erf(z / sqrt(2)))
    z = z * 0.7071067811865475
    g = 0.5 * z * (1.0 + tl.math.erf(z))
    tl.store(OUT + row, g)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1), dtype=x.dtype, device=x.device)
        _any_gelu_kernel[(x.shape[0],)](
            x, self.bias, out,
            self.in_features,
            BLOCK=1024,
        )
        return out
