import torch
import triton
import triton.language as tl


@triton.jit
def _nonzero_mul_kernel(X, OUT, multiplier, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(X + offsets, mask=mask)
    nonzero = x != 0
    multiplied = x * multiplier
    out = tl.where(nonzero, multiplied, tl.zeros_like(multiplied))
    tl.store(OUT + offsets, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.numel()
        result = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _nonzero_mul_kernel[grid](x, result, self.multiplier, N, BLOCK_SIZE=BLOCK_SIZE)
        return result
