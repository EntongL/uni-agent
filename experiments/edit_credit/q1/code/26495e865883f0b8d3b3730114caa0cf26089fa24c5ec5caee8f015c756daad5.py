import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_sqrt_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    total = N
    for off in range(pid * BLOCK, total, num * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        x = tl.load(X + idx, mask=mask)
        y = tl.sqrt(x * x)
        tl.store(Out + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        grid = (256,)
        _square_sqrt_kernel[grid](x, out, n, BLOCK=1024)
        return out
