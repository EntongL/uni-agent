import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_leaky_relu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for off in range(pid * BLOCK, N, num * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        x = tl.maximum(x, 0.0)
        x = tl.where(x > 0, x, 0.01 * x)
        tl.store(Out + idx, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        grid = (256,)
        _relu_leaky_relu_kernel[grid](x, out, n, BLOCK=1024)
        return out
