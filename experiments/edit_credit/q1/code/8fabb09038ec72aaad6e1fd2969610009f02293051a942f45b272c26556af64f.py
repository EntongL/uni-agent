import torch
import triton
import triton.language as tl


@triton.jit
def _affine_scalar_kernel(x_ptr, a_ptr, b_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    a = tl.load(a_ptr)
    b = tl.load(b_ptr)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    res = (x - a) * b
    tl.store(out_ptr + offs, res)


class ModelNew(torch.nn.Module):
    def __init__(self, a=None, b=None):
        super().__init__()
        if a is None:
            a = torch.zeros((), dtype=torch.float32)
        if b is None:
            b = torch.zeros((), dtype=torch.float32)
        self.a = a
        self.b = b

    def forward(self, x):
        scalar_in = x.dim() == 0
        xs = x.reshape(-1)
        n = xs.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        ys = torch.empty_like(xs)
        _affine_scalar_kernel[grid](xs, self.a, self.b, ys, BLOCK_SIZE=BLOCK_SIZE)
        if scalar_in:
            return ys.reshape(())
        return ys.reshape(x.shape)
