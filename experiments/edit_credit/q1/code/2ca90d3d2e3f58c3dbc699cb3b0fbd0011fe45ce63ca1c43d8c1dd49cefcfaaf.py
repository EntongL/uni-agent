import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_min_kernel(X, W, B, SCALE, OUT,
                   num_features, eps,
                   HAS_AFFINE, HAS_MIN,
                   BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < num_features

    x = tl.load(X + row * num_features + offs, mask=mask)
    if HAS_MIN:
        s = tl.load(SCALE)
        x = tl.minimum(x, s)

    mean = tl.sum(x, axis=0) / num_features
    diff = x - mean
    var = tl.sum(diff * diff, axis=0) / num_features
    rstd = 1.0 / tl.sqrt(var + eps)

    if HAS_AFFINE:
        w = tl.load(W + offs, mask=mask)
        b = tl.load(B + offs, mask=mask)
        y = (x - mean) * rstd * w + b
    else:
        y = (x - mean) * rstd

    tl.store(OUT + row * num_features + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, elementwise_affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.scale = nn.Parameter(torch.tensor([2.0]))
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x):
        out = torch.empty_like(x)
        N, F = x.shape
        BLOCK_SIZE = triton.next_power_of_2(F)
        _ln_min_kernel[(N,)](
            x, self.weight, self.bias, self.scale, out,
            F, self.eps,
            self.elementwise_affine, True,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
