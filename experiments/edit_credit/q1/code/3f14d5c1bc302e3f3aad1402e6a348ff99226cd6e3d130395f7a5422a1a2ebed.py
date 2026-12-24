import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(X, Out, M, fill_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for off in range(pid * BLOCK, M, nprog * BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < M
        x = tl.load(X + offs, mask=mask, other=0.0)
        out = tl.where(x == 0, tl.full([BLOCK], fill_value, dtype=x.dtype), x)
        tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        m = x.numel()
        grid = (256,)
        _masked_fill_kernel[grid](
            x, out, m, self.fill_value, BLOCK=1024,
            num_warps=4,
        )
        return out
