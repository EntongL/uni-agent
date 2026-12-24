import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _min_ln_kernel(X, OUT, WEIGHT, BIAS, SCALE,
                   n_cols,
                   eps,
                   AFFINE: tl.constexpr,
                   BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    base = row * n_cols
    x = tl.load(X + base + offs, mask=mask)
    s = tl.load(SCALE)
    x = tl.minimum(x, s)
    mean = tl.sum(x, 0) / n_cols
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, 0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)
    y = (x - mean) * rstd
    if AFFINE:
        w = tl.load(WEIGHT + offs, mask=mask)
        b = tl.load(BIAS + offs, mask=mask)
        y = y * w + b
    tl.store(OUT + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, elementwise_affine):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_features, eps, elementwise_affine)
        self.scale = nn.Parameter(torch.tensor([2.0]))
        self.num_features = num_features
        self.eps = eps
        self.elementwise_affine = elementwise_affine

    def forward(self, x):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _min_ln_kernel[(n_rows,)](
            x, out,
            self.layer_norm.weight, self.layer_norm.bias, self.scale,
            n_cols,
            self.eps,
            AFFINE=self.elementwise_affine,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
