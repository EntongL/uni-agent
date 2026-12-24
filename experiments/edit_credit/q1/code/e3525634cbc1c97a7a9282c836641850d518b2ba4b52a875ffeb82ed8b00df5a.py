import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.minimum(tl.maximum(x, 0.0), 1.0)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = ((n + BLOCK - 1) // BLOCK,)
        _clip_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
