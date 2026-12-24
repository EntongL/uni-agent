import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr,
                         C, HW,
                         BLOCK: tl.constexpr):
    row0 = tl.program_id(0)
    total = row0 * HW + tl.arange(0, BLOCK)
    row = total // HW
    h = total % HW

    ch_off = tl.arange(0, BLOCK)
    mask = ch_off < C

    base = row * (C * HW) + h
    x = tl.load(x_ptr + base + ch_off * HW, mask=mask)
    x = tl.tanh(x)
    x = tl.where(mask, x, float('-inf'))

    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    out = e / s

    tl.store(out_ptr + base + ch_off * HW, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        N = shape[0]
        C = shape[1]
        HW = int(shape[2] * shape[3])
        out = torch.empty_like(x)

        BLOCK = 32
        _tanh_softmax_kernel[(N,)](
            x, out, C, HW, BLOCK,
            num_warps=4,
        )
        return out
