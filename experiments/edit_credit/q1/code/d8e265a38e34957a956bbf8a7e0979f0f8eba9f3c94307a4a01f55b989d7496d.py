import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_fmod_kernel(X, Out, factor, numel, BLOCK: tl.constexpr):
    f = factor.to(tl.float32)
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, numel, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        x = tl.load(X + idx, mask=mask)
        y = tl.cos(x)
        q = tl.math.trunc(y / f)
        r = y - q * f
        tl.store(Out + idx, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, factor):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        self._fbuf = torch.empty(1, dtype=torch.float64)
        self._fbuf[0] = float(self.factor)
        grid = (256,)
        _cos_fmod_kernel[grid](x, out, self.factor, numel, BLOCK=4096)
        return out
