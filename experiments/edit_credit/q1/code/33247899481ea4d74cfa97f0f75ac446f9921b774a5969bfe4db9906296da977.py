import torch
import triton
import triton.language as tl


@triton.jit
def _affine_kernel(x_ptr, a_ptr, b_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    a = tl.load(a_ptr)
    b = tl.load(b_ptr)
    y = (x - a) * b
    tl.store(out_ptr + offs, y)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        x = x.reshape(-1)
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _affine_kernel[grid](x, self.a, self.b, out, BLOCK_SIZE=BLOCK_SIZE)
        return out
