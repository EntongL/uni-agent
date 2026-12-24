import torch
import triton
import triton.language as tl


@triton.jit
def _masked_mul_kernel(X, Y, MULT, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    res = tl.where(x != 0, x * MULT, 0.0)
    tl.store(Y + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        total = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _masked_mul_kernel[grid](x, y, self.multiplier, total, BLOCK_SIZE=BLOCK_SIZE)
        return y
