import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh(x):
    # tanh(x) = (e^x - e^-x) / (e^x + e^-x) = 1 - 2/(e^(2x)+1)
    ex = tl.exp(2.0 * x)
    return (ex - 1.0) / (ex + 1.0)


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, S, BLOCK_S: tl.constexpr):
    # grid over (C*S) programs; each program handles one (c,s) column of size S.
    pid = tl.program_id(0)
    c = pid // S
    s = pid % S

    offs = tl.arange(0, BLOCK_S)
    mask = offs < S

    xbase = x_ptr + (c * S + s)
    obase = out_ptr + (c * S + s)

    x = tl.load(xbase + offs, mask=mask, other=float('-inf')).to(tl.float32)
    t = _tanh(x)
    m = tl.max(t)
    e = tl.exp(t - m)
    denom = tl.sum(e)
    p = e / denom
    tl.store(obase + offs, p.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        C, S = x.shape[0], x.shape[1]
        out = torch.empty_like(x)
        BLOCK_S = triton.next_power_of_2(S)
        _tanh_softmax_kernel[(C * S,)](x, out, S, BLOCK_S=BLOCK_S)
        return out
