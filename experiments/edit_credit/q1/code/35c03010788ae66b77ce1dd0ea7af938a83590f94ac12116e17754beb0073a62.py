import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_layernorm_kernel(X, OUT, MASK, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    isinf = (x == float("inf")) | (x == float("-inf"))
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd
    tl.store(OUT + row * N + offs, y, mask=mask)
    tl.store(MASK + row * N + offs, isinf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        mask = torch.empty_like(x, dtype=torch.bool)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _isinf_layernorm_kernel[(M,)](x, out, mask, N, self.eps, BLOCK_SIZE=BLOCK_SIZE)
        return mask, out
