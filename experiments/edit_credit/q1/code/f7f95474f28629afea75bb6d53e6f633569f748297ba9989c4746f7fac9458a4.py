import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_kernel(x_ptr, w_ptr, b_ptr, y_ptr, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / N
    xm = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xm * xm, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    y = (xm * rstd) * w + b
    tl.store(y_ptr + row * N + offs, y, mask=mask)


@triton.jit
def _prod_kernel(y_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    y = tl.load(y_ptr + row * N + offs, mask=mask, other=1.0)
    neg = tl.sum((y < 0).to(tl.int32), axis=0)
    zero = tl.sum((y == 0).to(tl.int32), axis=0)
    ay = tl.maximum(tl.abs(y), 1e-30)
    s = tl.sum(tl.log(ay), axis=0)
    val = tl.exp(s)
    val = tl.where(zero > 0, 0.0, val)
    val = tl.where((neg % 2) == 1, -val, val)
    tl.store(out_ptr + row, val)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.register_buffer('weight', torch.ones(normalized_shape))
        self.register_buffer('bias', torch.zeros(normalized_shape))
        self.eps = 1e-5

    def forward(self, x):
        B, N = x.shape
        y = torch.empty((B, N), device=x.device, dtype=x.dtype)
        out = torch.empty((B, 1), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _ln_kernel[(B,)](x, self.weight, self.bias, y, N, self.eps, BLOCK_SIZE=BLOCK_SIZE)
        _prod_kernel[(B,)](y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
