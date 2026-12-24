import torch
import triton
import triton.language as tl


@triton.jit
def _nonzero_multiply_kernel(X, Y, multiplier, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask)
    # output = x * multiplier where x != 0, else 0
    res = tl.where(x != 0, x * multiplier, 0.0)
    tl.store(Y + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _nonzero_multiply_kernel[grid](
            x, y, self.multiplier, numel, BLOCK_SIZE=BLOCK_SIZE
        )
        return y
