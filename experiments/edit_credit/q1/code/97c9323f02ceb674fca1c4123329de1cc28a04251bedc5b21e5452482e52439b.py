import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_leaky_relu_kernel(X, Out, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask, other=0.0)
    result = tl.where(x > 0, x, x * 0.01)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _sum_leaky_relu_kernel[grid](
            x, out, numel, BLOCK=BLOCK, num_warps=4
        )
        return out
