import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(x_ptr, out_ptr, outer, K, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    i = pid // K
    j = pid % K
    base = x_ptr + i * K + j
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    x = tl.load(base + offs * outer, mask=mask, other=float('-inf')).to(tl.float32)

    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e * (1.0 / s)
    o = tl.exp(p)
    tl.store(out_ptr + i * K + j + offs * outer, o.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        outer, K, inner = x.shape
        N = outer * K
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _softmax_exp_kernel[(N,)](x, out, outer * inner, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
