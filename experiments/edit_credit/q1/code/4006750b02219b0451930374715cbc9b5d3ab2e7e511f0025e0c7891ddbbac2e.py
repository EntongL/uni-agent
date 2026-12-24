import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh(x):
    # tanh(x) = (e^x - e^-x)/(e^x + e^-x) = 1 - 2/(e^(2x)+1)
    ex = tl.exp(2.0 * x)
    return 1.0 - 2.0 / (ex + 1.0)


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, C, S, BLOCK_C: tl.constexpr):
    # Operates on the CONTIGUOUS base tensor (shape [B, C, S, S], contiguous
    # dims (b, c, i, j) with flat addr = b*(C*S*S) + c*S*S + i*S + j).  x_ptr /
    # out_ptr point to the contiguous base (forward passes x.reshape(-1) and a
    # contiguous output buffer).  For one (b, i, j) pair the 3 channels live at
    # contiguous addresses offs*S*S + base; softmax over the 3 channels.
    pid = tl.program_id(0)            # pid = i*S + j  (0 .. S*S-1)
    i = pid // S
    j = pid % S
    b = tl.program_id(1)

    offs = tl.arange(0, BLOCK_C)
    cmask = offs < C
    base = b * (C * S * S) + i * S + j
    addr = offs * S * S + base

    x = tl.load(x_ptr + addr, mask=cmask, other=float('-inf')).to(tl.float32)
    t = _tanh(x)
    m = tl.max(t)
    e = tl.exp(t - m)
    denom = tl.sum(e)
    p = e / denom
    tl.store(out_ptr + addr, p.to(out_ptr.dtype.element_ty), mask=cmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        S = H * W
        out = torch.empty_like(x)
        xbase = x.reshape(-1)
        obase = out.reshape(-1)
        BLOCK_C = triton.next_power_of_2(C)
        _tanh_softmax_kernel[(S * S, B)](xbase, obase, C, S, BLOCK_C=BLOCK_C)
        return out
