import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, N, H, W, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    x = tl.math.tanh(x)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    out = e / s
    obase = out_ptr + pid * N
    tl.store(obase + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, N, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        M = H * W
        BLOCK_SIZE = triton.next_power_of_2(N)
        _tanh_softmax_kernel[(B * M,)](x, out, N, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
