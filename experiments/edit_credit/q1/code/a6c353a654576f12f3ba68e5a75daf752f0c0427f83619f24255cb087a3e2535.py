import torch
import triton
import triton.language as tl


@triton.jit
def _affine_kernel(x_ptr, a_ptr, b_ptr, y_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    a = tl.load(a_ptr)
    b = tl.load(b_ptr)
    y = (x - a) * b
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _affine_kernel[grid](x, self.a, self.b, y, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return y
