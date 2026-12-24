import torch
import triton
import triton.language as tl


@triton.jit
def _mul_zero_k(X, Y, numel, MULT, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask, other=0.0)
    z = tl.zeros_like(x)
    out = tl.where(x == 0.0, z, x * MULT)
    tl.store(Y + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = int(x.numel())
        y = torch.empty_like(x)
        if numel > 0:
            _mul_zero_k[(1,)](x, y, numel, self.multiplier, BLOCK_SIZE=1024)
        return y
