import torch
import triton
import triton.language as tl


@triton.jit
def _mask_mul_kernel(x_ptr, out_ptr, multiplier, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    res = tl.where(x != 0.0, x * multiplier, 0.0)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xflat = x.view(-1)
        N = xflat.numel()
        out = torch.empty_like(xflat)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mask_mul_kernel[grid](xflat, out, self.multiplier, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.view_as(x)
