import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, B, N, M, NUM_ROWS, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    row_per_prog = tl.cdiv(NUM_ROWS, tl.num_programs(0))
    start = pid * row_per_prog
    end = tl.minimum(start + row_per_prog + pid, NUM_ROWS)
    for r in range(start, end):
        b = r // M
        mw = r % M
        base = (b * M + mw) * N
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
        M = H * W
        NUM_ROWS = B * M
        BLOCK_SIZE = triton.next_power_of_2(N)
        _tanh_softmax_kernel[(256,)](x, out, B, N, M, NUM_ROWS, BLOCK_SIZE=BLOCK_SIZE)
        return out
