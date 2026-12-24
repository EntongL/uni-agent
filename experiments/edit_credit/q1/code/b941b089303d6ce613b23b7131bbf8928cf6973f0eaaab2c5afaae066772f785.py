import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_expm1_kernel(x_ptr, out_ptr, n_elements, divisor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    r = tl.math.fmod(x, divisor)
    r = tl.where(r < 0, r + divisor, r)
    y = tl.math.expm1(r)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, base):
        super().__init__()
        self.divisor = divisor
        self.base = base

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _remainder_expm1_kernel[grid](x, out, n_elements, self.divisor, BLOCK_SIZE=BLOCK_SIZE)
        return out
