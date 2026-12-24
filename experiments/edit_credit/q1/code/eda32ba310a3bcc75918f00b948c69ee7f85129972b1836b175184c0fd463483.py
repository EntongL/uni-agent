import torch
import triton
import triton.language as tl


@triton.jit
def _nz_mul_kernel(x_ptr, out_ptr, n_elements, multiplier, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    is_nonzero = x != 0
    y = tl.where(is_nonzero, x * multiplier, 0.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.view(-1)
        n_elements = x_flat.numel()
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _nz_mul_kernel[grid](x_flat, out, n_elements, self.multiplier, BLOCK_SIZE=BLOCK_SIZE)
        return out.view_as(x)
