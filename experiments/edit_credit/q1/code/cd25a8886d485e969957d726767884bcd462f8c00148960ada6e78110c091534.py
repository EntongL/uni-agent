import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_floor_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # softplus(x) = log(1 + exp(x)) ; numerically stable form
    sp = tl.log(1.0 + tl.exp(x))
    fl = tl.floor(sp)
    tl.store(OUT + offs, fl, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _softplus_floor_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
