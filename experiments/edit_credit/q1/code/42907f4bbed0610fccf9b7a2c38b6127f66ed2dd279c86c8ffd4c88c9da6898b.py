import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_prod_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                    N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0)
    mean = tl.sum(x, 0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + offs, mask=mask, other=0.0)
    b = tl.load(bias_ptr + offs, mask=mask, other=0.0)
    y = xc * rstd * w + b
    prod = tl.prod(y, 0)
    out_base = out_ptr + row * N
    tl.store(out_base + offs, tl.where(mask, y, 0.0), mask=mask)
    tl.store(out_base, prod)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.n = int(normalized_shape[0])
        self.eps = 1e-5
        self.register_buffer('weight', torch.ones(self.n))
        self.register_buffer('bias', torch.zeros(self.n))

    def forward(self, x):
        N = self.n
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _ln_prod_kernel[(x.shape[0],)](
            x, self.weight, self.bias, out, N, self.eps,
            BLOCK_SIZE=BLOCK_SIZE)
        return out[:, :1]


batch_size = 64
seq_len = 128
normalized_shape = (seq_len,)


def get_inputs():
    return [torch.randn(batch_size, seq_len)]


def get_init_inputs():
    return [normalized_shape]
