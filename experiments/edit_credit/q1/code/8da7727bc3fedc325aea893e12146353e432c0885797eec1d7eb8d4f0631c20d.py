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
def _tanh_softmax_kernel(x_ptr, out_ptr, C, S, NS, BLOCK_C: tl.constexpr):
    # x is [B, C, S, S]; the softmax column of length C lives at a fixed
    # channel offset, exactly like the dim=1 softmax of F.softmax on [B, C, S, S].
    # Column total = NS = B * C * S. Each program processes a strided set of
    # columns (fixed grid of 256, loop with tl.num_programs(0)).
    offs = tl.arange(0, BLOCK_C)
    cmask = offs < C
    # address for column j at channel offs: b*(C*S*S) + offs*S + cs, cs = c*S + s
    # decompose j = b*NS2 + cs, NS2 = C*S  -> b = j//NS2, cs = j%NS2
    NS2 = C * S

    for j in tl.range(0, NS, tl.num_programs(0)):
        jj = j + tl.program_id(0)
        b = jj // NS2
        cs = jj % NS2
        addr = b * (NS2 * S) + offs * S + cs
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
        NS = B * C * S
        out = torch.empty_like(x)
        BLOCK_C = triton.next_power_of_2(C)
        _tanh_softmax_kernel[(256,)](x, out, C, S, NS, BLOCK_C=BLOCK_C)
        return out
