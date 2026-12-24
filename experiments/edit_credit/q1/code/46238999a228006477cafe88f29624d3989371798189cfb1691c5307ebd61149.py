import torch
import triton
import triton.language as tl


@triton.jit
def _nonzero_multiply_kernel(x_ptr, out_ptr, multiplier, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    x = tl.load(x_ptr + offsets, mask=mask)
    res = tl.where(x != 0.0, x * multiplier, 0.0)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _nonzero_multiply_kernel[grid](x, out, self.multiplier, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
