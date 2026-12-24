import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_prod_kernel(X, W, B, OUT,
                            M,
                            N,
                            eps,
                            BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + row * N + offs)
    mean = tl.sum(x, axis=0) / N
    xcenter = x - mean
    var = tl.sum(xcenter * xcenter, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + offs)
    b = tl.load(B + offs)
    y = (xcenter * rstd) * w + b
    s = tl.sum(tl.log(y), axis=0)
    prod = tl.exp(s)
    tl.store(OUT + row, prod)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.register_buffer("weight", torch.ones(normalized_shape, dtype=torch.float32))
        self.register_buffer("bias", torch.zeros(normalized_shape, dtype=torch.float32))
        self.normalized_shape = normalized_shape
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = self.normalized_shape[0]
        out = torch.empty((M, 1), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _layer_norm_prod_kernel[(M,)](x, self.weight, self.bias, out,
                                      M, N, self.eps,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return out
