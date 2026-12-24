import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=1.0)
    prod = tl.prod(x, axis=0)
    tl.store(OUT, prod)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.numel()
        out = torch.empty((), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _prod_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        # torch.prod(x) -> 0-d tensor; torch.argmax of a 0-d tensor -> 0
        res = torch.argmax(out)
        return res
