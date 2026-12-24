import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_prod_kernel(X, W, B, OUT, eps, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    xptr = X + row * N + offs
    x = tl.load(xptr).to(tl.float32)
    mean = tl.sum(x, 0) / N
    xc = x - mean
    var = tl.sum(xc * xc, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + offs)
    b = tl.load(B + offs)
    y = xc * rstd * w + b
    y1 = (y - 1.0) * 0.5
    ay1 = tl.abs(y1)
    log2prod = tl.sum(tl.log2(ay1), 0) + tl.sum(tl.log2(tl.abs(1.0 + y1)), 0)
    prod = tl.exp2(log2prod)
    tl.store(OUT + row, prod)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, (tuple, list)):
            n = normalized_shape[-1]
        else:
            n = normalized_shape
        self.register_parameter("weight", nn.Parameter(torch.ones(n)))
        self.register_parameter("bias", nn.Parameter(torch.zeros(n)))
        self.normalized_shape = normalized_shape
        self.eps = 1e-5
        self.n = int(n)

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M, 1), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _ln_prod_kernel[(M,)](x, self.weight, self.bias, out, self.eps, N,
                              BLOCK_SIZE=BLOCK_SIZE)
        return out
