import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_ln_kernel(Xp, Wp, Bp, Sp, Outp, N, eps, BLOCK_SIZE: tl.constexpr, HAS_AFFINE: tl.constexpr):
    row = tl.program_id(0)
    base = Xp + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(base + offs)
    s = tl.load(Sp)
    x = tl.minimum(x, s)
    mean = tl.sum(x, axis=0) / N
    d = x - mean
    var = tl.sum(d * d, axis=0) / N
    rstd = tl.math.rsqrt(var + eps)
    xn = d * rstd
    if HAS_AFFINE:
        w = tl.load(Wp + offs)
        b = tl.load(Bp + offs)
        xn = xn * w + b
    tl.store(Outp + row * N + offs, xn)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, elementwise_affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.scale = nn.Parameter(torch.tensor([2.0]))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        _clamp_ln_kernel[(M,)](
            x, self.weight, self.bias, self.scale, out, N, self.eps,
            BLOCK_SIZE=N, HAS_AFFINE=self.elementwise_affine,
        )
        return out
