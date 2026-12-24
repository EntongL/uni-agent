import torch
import triton
import triton.language as tl


@triton.jit
def _nonzero_mul_kernel(X, OUT, multiplier, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(X + offsets, mask=mask)
    # where(x != 0, x * multiplier, 0)
    out = tl.where(x != 0, x * multiplier, 0.0)
    tl.store(OUT + offsets, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.reshape(-1)
        total_elements = x_flat.numel()
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _nonzero_mul_kernel[grid](x_flat, out, self.multiplier, total_elements,
                                  BLOCK_SIZE=BLOCK_SIZE)
        return out.view_as(x)
