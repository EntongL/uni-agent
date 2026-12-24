import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_prod_kernel(X, W, B, OUT, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + row * N + offs, mask=offs < N, other=0.0).to(tl.float32)
    xsum = tl.sum(x)
    xc = x - (xsum / N)
    var = tl.sum(xc * xc) / N
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(W, mask=offs < N, other=0.0).to(tl.float32)
    b = tl.load(B, mask=offs < N, other=0.0).to(tl.float32)
    y = xc * rstd * w + b
    # Exact sequential product y[0]*y[1]*...*y[N-1] in left-to-right order,
    # bit-for-bit identical to torch.prod (no reassociation).
    prod = 1.0
    for i in range(N):
        prod = prod * tl.sum(tl.where(offs == i, y, 0.0))
    tl.store(OUT + row, prod)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape)
        self._eps = self.layer_norm.eps
        self._weight = self.layer_norm.weight
        self._bias = self.layer_norm.bias

    def forward(self, x):
        x2 = x.reshape(-1, x.shape[-1])
        M, N = x2.shape
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _ln_prod_kernel[(M,)](
            x2, self._weight, self._bias, out, N, self._eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(*x.shape[:-1], 1)
