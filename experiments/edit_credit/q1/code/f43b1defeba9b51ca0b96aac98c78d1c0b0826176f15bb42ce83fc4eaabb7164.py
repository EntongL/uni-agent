import torch
import triton
import triton.language as tl


@triton.jit
def _affine_kernel(x_ptr, a_ptr, b_ptr, out_ptr):
    x = tl.load(x_ptr)
    a = tl.load(a_ptr)
    b = tl.load(b_ptr)
    res = x * b - a
    tl.store(out_ptr, res)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        x = x.contiguous()
        a = self.a.contiguous()
        b = self.b.contiguous()
        out = torch.empty_like(x)
        _affine_kernel[(1,)](x, a, b, out)
        return out
