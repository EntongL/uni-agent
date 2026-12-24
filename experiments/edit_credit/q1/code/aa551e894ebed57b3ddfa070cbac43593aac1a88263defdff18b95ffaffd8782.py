import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_fmod_kernel(X, Out, factor, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    f = factor.to(tl.float32)
    for off in range(pid * BLOCK, numel, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        x = tl.load(X + idx, mask=mask)
        y = tl.cos(x)
        q = tl.floor(y / f)
        r = y - q * f
        tl.store(Out + idx, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, factor):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        grid = (256,)
        _cos_fmod_kernel[grid](x, out, float(self.factor), numel, BLOCK=4096)
        return out
