import torch
import triton
import triton.language as tl


@triton.jit
def _affine_scalar_kernel(x_ptr, a_ptr, b_ptr, out_ptr):
    xi = tl.load(x_ptr)
    ai = tl.load(a_ptr)
    bi = tl.load(b_ptr)
    res = (xi - ai) * bi
    tl.store(out_ptr, res)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        _affine_scalar_kernel[(1,)](x, self.a, self.b, out)
        return out
