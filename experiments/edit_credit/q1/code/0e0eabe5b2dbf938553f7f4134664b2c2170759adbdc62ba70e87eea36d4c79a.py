import torch
import triton
import triton.language as tl


@triton.jit
def _add_scalar_inplace_kernel(x_ptr, n, scalar, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(x_ptr + offs, x + scalar, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        flat = x.reshape(-1)
        BLOCK = 1024
        grid = triton.cdiv(n, BLOCK)
        _add_scalar_inplace_kernel[(grid,)](flat, n, self.scalar, BLOCK_SIZE=BLOCK)
        return flat
