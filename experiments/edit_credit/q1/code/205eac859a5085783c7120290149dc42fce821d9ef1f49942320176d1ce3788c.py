import torch
import triton
import triton.language as tl


@triton.jit
def _affine_kernel(x_ptr, a_ptr, b_ptr, y_ptr, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    a = tl.load(a_ptr)
    b = tl.load(b_ptr)
    x = tl.load(x_ptr + offs)
    y = (x - a) * b
    tl.store(y_ptr + offs, y)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _affine_kernel[grid](x, self.a, self.b, y, BLOCK_SIZE=BLOCK_SIZE)
        return y
