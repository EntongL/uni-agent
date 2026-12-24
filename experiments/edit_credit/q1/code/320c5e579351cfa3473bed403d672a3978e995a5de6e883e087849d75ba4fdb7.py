import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_min_kernel(X, Y, Weight, Bias, SCALE,
                   eps, N, BLOCK_SIZE: tl.constexpr, AFFINE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = X + row * N
    x = tl.load(base + offs, mask=mask)
    s = tl.load(SCALE)
    x = tl.minimum(x, s)
    mean = tl.sum(x, axis=0) / N
    x = tl.where(mask, x, 0.0)
    xc = x - mean
    var = tl.sum(xc * xc, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    out = xc * rstd
    if AFFINE:
        w = tl.load(Weight + offs, mask=mask)
        b = tl.load(Bias + offs, mask=mask)
        out = out * w + b
    tl.store(Y + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, elementwise_affine):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_features, eps, elementwise_affine)
        self.scale = nn.Parameter(torch.tensor([2.0]))
        self.num_features = num_features
        self.eps = eps
        self.elementwise_affine = elementwise_affine

    def forward(self, x):
        y = torch.empty_like(x)
        N = self.num_features
        BLOCK_SIZE = triton.next_power_of_2(N)
        row = x.shape[0]
        _ln_min_kernel[(row,)](
            x, y,
            self.layer_norm.weight,
            self.layer_norm.bias,
            self.scale,
            self.eps, N,
            BLOCK_SIZE=BLOCK_SIZE,
            AFFINE=self.elementwise_affine,
        )
        return y
