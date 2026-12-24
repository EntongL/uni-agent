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
def _tanh_softmax_kernel(x_ptr, out_ptr, C, S, BLOCK_S: tl.constexpr):
    # One program per (channel, spatial) pair.  x is [B, C, S, S]; the softmax
    # column of length C lives at a fixed channel offset, exactly like the
    # dim=1 softmax of F.softmax on [B, C, S, S].
    pid = tl.program_id(0)
    # pid enumerates (c, spatial): spatial-major within a batch row of C*S
    cs = pid % (C * S)      # position inside one batch row (c*S + s)
    b = pid // (C * S)      # batch index

    offs = tl.arange(0, BLOCK_S)
    mask = offs < C
    addr = b * (C * S * S) + offs * S + cs

    x = tl.load(x_ptr + addr, mask=mask, other=float('-inf')).to(tl.float32)
    t = _tanh(x)
    m = tl.max(t)
    e = tl.exp(t - m)
    denom = tl.sum(e)
    p = e / denom
    tl.store(out_ptr + addr, p.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        S = H * W
        out = torch.empty_like(x)
        BLOCK_C = triton.next_power_of_2(C)
        grid = (B * C * S,)
        _tanh_softmax_kernel[grid](x, out, C, S, BLOCK_S=BLOCK_C)
        return out
