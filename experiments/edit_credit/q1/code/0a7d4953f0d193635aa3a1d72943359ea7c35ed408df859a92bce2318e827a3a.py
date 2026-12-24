import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_where_kernel(X, Out, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    idx = base + tl.arange(0, BLOCK_SIZE)
    vals = tl.load(X + idx)
    sig = tl.sigmoid(vals)
    result = tl.where(sig > 0.5, 1.0, -1.0)
    tl.store(Out + idx, result)


class ModelNew(nn.Module):
    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 4096
        num_blocks = (total + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid = (num_blocks,)
        _sigmoid_where_kernel[grid](x, out, BLOCK_SIZE=BLOCK_SIZE)
        return out
