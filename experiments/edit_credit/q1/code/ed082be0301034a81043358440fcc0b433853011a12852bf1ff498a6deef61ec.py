import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flat_softmax_exp_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('-inf')).to(tl.float32)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    o = tl.exp(p)
    tl.store(out_ptr + offs, o.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _flat_softmax_exp_kernel[(1,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
