import torch
import triton
import triton.language as tl


@triton.jit
def _log2_elementwise(X, Out, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask)
    y = tl.log2(x)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 8192
        grid = (256,)
        _log2_elementwise[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
