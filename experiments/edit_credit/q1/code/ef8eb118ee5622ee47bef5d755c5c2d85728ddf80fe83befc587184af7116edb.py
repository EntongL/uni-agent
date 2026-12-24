import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_silu_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    for it in range(0, (N - base) // BLOCK_SIZE):
        offs = base + it * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(X + offs)
        pos = x >= 0.0
        xp = tl.where(pos, x, -x)
        # tanh(|x|) via positive-argument exp only: (e^|x|-1)/(e^|x|+1)
        e = tl.exp(xp)
        t = (e - 1.0) / (e + 1.0)
        # silu(t) = t / (1 + e^-t); t >= 0 here so e^-t uses a positive argument
        s = t / (1.0 + tl.exp(-t))
        out = tl.where(pos, s, -s)
        tl.store(OUT + offs, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _tanh_silu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
