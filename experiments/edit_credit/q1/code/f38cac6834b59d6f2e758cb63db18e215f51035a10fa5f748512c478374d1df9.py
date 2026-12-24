import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(X, Out, N, FILL, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for base in range(pid * BLOCK, N, nprog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        y = tl.where(x == 0, tl.full([BLOCK], FILL, dtype=x.dtype), x)
        tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 4096
        grid = (256,)
        _masked_fill_kernel[grid](
            x, out, n, self.fill_value,
            BLOCK=BLOCK,
        )
        return out
