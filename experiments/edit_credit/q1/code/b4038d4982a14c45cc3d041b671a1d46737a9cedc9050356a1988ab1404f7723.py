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

    acc = tl.full((), 1.0, tl.float32)
    for j in tl.static_range(BLOCK_SIZE):
        if j < N:
            v = tl.load(base + j)
            xcj = v - mean
            wj = tl.load(weight_ptr + j)
            bj = tl.load(bias_ptr + j)
            yj = xcj * rstd * wj + bj
            acc = acc * yj
    tl.store(out_ptr + row, acc)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.n = int(normalized_shape[0])
        self.eps = 1e-5
        self.register_buffer('weight', torch.ones(self.n))
        self.register_buffer('bias', torch.zeros(self.n))

    def forward(self, x):
        N = self.n
        out = torch.empty(x.shape[0], 1, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _ln_prod_kernel[(x.shape[0],)](
            x, self.weight, self.bias, out, N, self.eps,
            BLOCK_SIZE=BLOCK_SIZE)
        return out


batch_size = 64
seq_len = 128
normalized_shape = (seq_len,)


def get_inputs():
    return [torch.randn(batch_size, seq_len)]


def get_init_inputs():
    return [normalized_shape]
