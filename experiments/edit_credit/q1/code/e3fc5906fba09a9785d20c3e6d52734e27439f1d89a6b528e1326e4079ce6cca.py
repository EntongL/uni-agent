import torch
import triton
import triton.language as tl


@triton.jit
def _nz_mul_kernel(x_ptr, out_ptr, n_elem, multiplier, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    out = tl.where(x != 0, x * multiplier, 0.0)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elem = x.numel()
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _nz_mul_kernel[grid](x_flat, out_flat, n_elem, self.multiplier, BLOCK_SIZE=BLOCK_SIZE)
        return out
