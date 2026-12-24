import torch
import triton
import triton.language as tl


@triton.jit
def _nonzero_mul_kernel(X, OUT, numel, multiplier, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask)
    nz = x != 0
    out = tl.where(nz, x * multiplier, 0.0)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        numel = x.numel()
        if numel == 0:
            return out
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _nonzero_mul_kernel[grid](x, out, numel, self.multiplier, BLOCK_SIZE=BLOCK_SIZE)
        return out
