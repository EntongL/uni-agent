import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_prod_kernel(X, W, B, Out,
                    N, S, eps,
                    BLOCK_SIZE: tl.constexpr):
    # fixed grid of 256 programs; each program handles one row of the [N, S] matrix
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    row = pid
    base = X + row * S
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

    # product of the normalized row: per-lane masked-sum reduction
    prod = 1.0
    for i in range(0, S):
        v = tl.sum(tl.where(offs == i, y, 0.0), 0)
        prod = prod * v
    prod = tl.where(row < N, prod, 0.0)
    tl.store(Out + row, prod, mask=row < N)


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
        grid = (256,)
        _ln_prod_kernel[grid](x2, w, b, out, N, S, self.eps,
                              BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x.shape[:-1] + (1,))
