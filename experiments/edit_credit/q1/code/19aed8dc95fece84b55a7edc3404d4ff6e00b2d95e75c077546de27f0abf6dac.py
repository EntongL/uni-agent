import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_mul_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.cdiv(N, BLOCK)
    for i in range(pid, total, tl.num_programs(0)):
        off = i * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        x = tl.load(X + off, mask=mask)
        y = tl.math.tanh(x) * 2
        tl.store(Out + off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        _tanh_mul_kernel[(256,)](x, out, n, BLOCK=4096)
        return out
