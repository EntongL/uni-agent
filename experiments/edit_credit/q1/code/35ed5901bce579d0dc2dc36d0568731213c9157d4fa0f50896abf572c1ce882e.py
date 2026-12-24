import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_max_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xc = tl.ceil(x)
    res = tl.maximum(xc, tl.full((), 0.5, dtype=xc.dtype))
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _ceil_max_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
