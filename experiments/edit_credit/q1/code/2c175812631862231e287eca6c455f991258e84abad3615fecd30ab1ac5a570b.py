import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_pow_kernel(a_ptr, b_ptr, out_ptr, dim_a, dim_b, exponent):
    i = tl.program_id(0)
    j = tl.program_id(1)
    a_val = tl.load(a_ptr + i)
    b_val = tl.load(b_ptr + j)
    c = a_val * b_val
    d = tl.math.pow(c, exponent)
    tl.store(out_ptr + i * dim_b + j, d)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_a, dim_b, exponent):
        super(ModelNew, self).__init__()
        self.a = torch.nn.Parameter(torch.randn(dim_a))
        self.b = torch.nn.Parameter(torch.randn(dim_b))
        self.exponent = exponent
        self.dim_a = dim_a
        self.dim_b = dim_b

    def forward(self, x):
        out = torch.empty((self.dim_a, self.dim_b), device=self.a.device, dtype=self.a.dtype)
        grid = (self.dim_a, self.dim_b)
        _einsum_pow_kernel[grid](
            self.a, self.b, out, self.dim_a, self.dim_b, self.exponent
        )
        return out
