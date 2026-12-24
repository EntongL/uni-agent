import torch
import triton
import triton.language as tl


@triton.jit
def _sub_mul_kernel(x_ptr, a_ptr, b_ptr, out_ptr):
    x = tl.load(x_ptr)
    a = tl.load(a_ptr)
    b = tl.load(b_ptr)
    result = (x - a) * b
    tl.store(out_ptr, result)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _sub_mul_kernel[(1,)](x, self.a, self.b, out)
        return out
