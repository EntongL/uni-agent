import torch
import triton
import triton.language as tl


@triton.jit
def _mul_k(X, Y, numel, MULT, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    while tl.max(offs) < numel:
        v = tl.load(X + offs)
        tl.store(Y + offs, v * MULT + 0.0)
        offs += nprog * BLOCK_SIZE


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = int(x.numel())
        if numel == 0:
            return torch.empty_like(x)
        y = torch.empty_like(x)
        BS = 32
        _mul_k[(256,)](x, y, numel, self.multiplier, BLOCK_SIZE=BS)
        return y
