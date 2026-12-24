import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_logical_and_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for off in range(pid * BLOCK, N, num * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        y = tl.load(Y + idx, mask=mask)
        x = tl.minimum(tl.maximum(x, 0.0), 6.0)
        out = (x != 0.0) & (y != 0.0)
        tl.store(Out + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (256,)
        _relu6_logical_and_kernel[grid](x, y, out, n, BLOCK=4096)
        return out
