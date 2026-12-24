import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_fmod_kernel(X, Out, F, numel, BLOCK: tl.constexpr):
    f = tl.load(F)
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, numel, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        y = tl.cos(tl.load(X + idx, mask=mask))
        r = y - tl.floor(tl.div_rn(y, f)) * f
        tl.store(Out + idx, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, factor):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        f = torch.full((1,), float(self.factor), dtype=x.dtype, device=x.device)
        grid = (256,)
        _cos_fmod_kernel[grid](x, out, f, numel, BLOCK=4096)
        return out
