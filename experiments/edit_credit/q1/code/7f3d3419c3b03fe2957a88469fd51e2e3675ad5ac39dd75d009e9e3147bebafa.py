import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice


def _prod_combine(a, b):
    return a * b


@triton.jit
def _prod_isinf_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    acc = tl.full((BLOCK_SIZE,), 1.0, dtype=tl.float32)
    for start in tl.range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        vals = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        vals = tl.where(mask, vals, 1.0)
        acc = acc * vals
    prod_val = tl.reduce(acc, 0, _prod_combine)
    is_inf = libdevice.isinf(prod_val)
    tl.store(OUT + row, is_inf)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor_shape = tensor_shape

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M,), device=x.device, dtype=torch.bool)
        BLOCK_SIZE = max(triton.next_power_of_2(N), 2)
        _prod_isinf_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
