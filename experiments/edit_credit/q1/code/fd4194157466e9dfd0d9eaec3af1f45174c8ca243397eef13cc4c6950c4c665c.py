import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, B, N, H, W, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)
    HW = H * W
    NUM_ROWS = B * HW
    row_per_prog = (NUM_ROWS + num_prog - 1) // num_prog
    start = pid * row_per_prog
    end = start + row_per_prog
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    for r in range(start, end):
        b = r // HW
        hw = r % HW
        base = (b * HW + hw) * N
        x = tl.load(x_ptr + base + offs, mask=mask, other=float('-inf'))
        x = tl.math.tanh(x)
        m = tl.max(x, axis=0)
        e = tl.exp(x - m)
        s = tl.sum(e, axis=0)
        out = e / s
        tl.store(out_ptr + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, N, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _tanh_softmax_kernel[(256,)](x, out, B, N, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
