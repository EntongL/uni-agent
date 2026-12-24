import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_square_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(X + offsets, mask=mask)
    sq = x * x
    # SiLU(t) = t * sigmoid(t) = t / (1 + exp(-t))
    silu = sq / (1.0 + tl.exp(-sq))
    tl.store(OUT + offsets, silu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _silu_square_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
