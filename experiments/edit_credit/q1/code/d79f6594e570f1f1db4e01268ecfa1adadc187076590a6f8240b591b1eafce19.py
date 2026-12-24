import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_fmod_kernel(X, Out, N, factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, N, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        y = tl.cos(x)
        y = tl.fmod(y, factor)
        tl.store(Out + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, factor):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (256,)
        _cos_fmod_kernel[grid](x, out, n, self.factor, BLOCK=1024)
        return out
