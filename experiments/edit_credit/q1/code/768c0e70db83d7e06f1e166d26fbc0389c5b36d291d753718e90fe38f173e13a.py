import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_neg_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.maximum(-x, 0.0)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        x_c = x.contiguous()
        out_c = out.contiguous()
        N = x_c.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _relu_neg_kernel[grid](x_c, out_c, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
