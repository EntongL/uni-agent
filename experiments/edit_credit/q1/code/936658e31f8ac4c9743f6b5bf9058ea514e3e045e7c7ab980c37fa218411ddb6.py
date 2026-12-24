import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_prod_kernel(X, W, B, Out,
                    S, eps,
                    BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * S
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < S
    x = tl.load(base + offs, mask=mask, other=0.0)

    mean = tl.sum(x, 0) / S
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / S
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=1.0)
    y = (x - mean) * rstd * w + b
    y = tl.where(mask, y, 1.0)

    # product via vectorized pairwise tree reduction (sums only, no tl.prod)
    acc = y
    cs = BLOCK_SIZE
    while cs > 1:
        half = cs // 2
        r2 = tl.reshape(acc, (half, 2))
        a = tl.sum(tl.where(tl.arange(0, 2)[None, :] == 0, r2, 0.0), 1)
        bsum = tl.sum(tl.where(tl.arange(0, 2)[None, :] == 1, r2, 0.0), 1)
        m = tl.arange(0, BLOCK_SIZE) < half
        acc = tl.where(m, a * bsum, 0.0)
        cs = half
    prod = tl.sum(acc, 0)
    tl.store(Out + row, prod)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape)
        self.eps = self.layer_norm.eps

    def forward(self, x):
        w = self.layer_norm.weight
        b = self.layer_norm.bias
        S = x.shape[-1]
        x2 = x.reshape(-1, S)
        N = x2.shape[0]
        out = torch.empty((N, 1), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(S)
        _ln_prod_kernel[(N,)](x2, w, b, out, S, self.eps,
                              BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x.shape[:-1] + (1,))
