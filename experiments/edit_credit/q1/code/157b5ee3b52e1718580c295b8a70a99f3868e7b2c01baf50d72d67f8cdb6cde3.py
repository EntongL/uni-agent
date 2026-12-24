import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, n1, n2, n3, dim_size, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    i2 = pid % n2
    tmp = pid // n2
    i1 = tmp % n1
    i0 = tmp // n1
    row = (i0 * n1 + i1) * n2 * n3 + i2 * n3
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < dim_size
    base = x_ptr + row * dim_size
    vals = tl.load(base + offs, mask=mask, other=float('-inf'))
    sigmoid = 1.0 / (1.0 + tl.exp(-vals))
    vals = 2.0 * sigmoid - 1.0
    m = tl.max(vals, 0)
    e = tl.exp(vals - m)
    denom = tl.sum(e, 0)
    res = e / denom
    tl.store(out_ptr + row * dim_size + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        s0, s1, s2, s3 = x.shape
        dim = s1
        BLOCK_SIZE = triton.next_power_of_2(dim)
        _tanh_softmax_kernel[(s0 * s2 * s3,)](x, out, s0, s2, s3, dim, BLOCK_SIZE=BLOCK_SIZE)
        return out
