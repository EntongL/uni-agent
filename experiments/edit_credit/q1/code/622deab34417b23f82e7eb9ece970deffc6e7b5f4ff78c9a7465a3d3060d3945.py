import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, C, H, W, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npt = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < C
    e = pid
    while e < total:
        w = e % W
        hw = e // W
        h = hw % H
        b = hw // H
        base = ((b * C + 0) * H + h) * W + w
        p = x_ptr + base * C + offs
        v = tl.load(p, mask=m, other=float('-inf'))
        sig = 1.0 / (1.0 + tl.exp(-v))
        v = 2.0 * sig - 1.0
        ex = tl.exp(v - tl.max(v, 0))
        s = tl.sum(ex, 0)
        tl.store(out_ptr + base * C + offs, ex / s, mask=m)
        e += npt


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        total = B * H * W * C
        BLOCK_SIZE = triton.next_power_of_2(C)
        _tanh_softmax_kernel[(256,)](x, out, C, H, W, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
