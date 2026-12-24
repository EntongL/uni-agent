import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(x_ptr, out_ptr, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * K
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    x = tl.load(base + offs, mask=mask, other=float('-inf'))

    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    o = tl.exp(p)
    tl.store(out_ptr + row * K + offs, o, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, K = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _softmax_exp_kernel[(N,)](x, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
