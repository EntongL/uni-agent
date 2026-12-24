import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_fmod_kernel(X, Out, Factor, numel, BLOCK: tl.constexpr):
    f = tl.load(Factor)
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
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
        self._fbuf = None

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        if self._fbuf is None:
            self._fbuf = torch.empty(1, dtype=x.dtype)
        self._fbuf[0] = float(self.factor)
        grid = (256,)
        _cos_fmod_kernel[grid](x, out, self._fbuf, numel, BLOCK=4096)
        return out
