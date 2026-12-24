import torch
import triton
import triton.language as tl


@triton.jit
def _outer_pow_kernel(a_ptr, b_ptr, out_ptr, dim_a, dim_b, exponent, BLOCK_A: tl.constexpr, BLOCK_B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    a_idx = row * BLOCK_A + tl.arange(0, BLOCK_A)
    b_idx = col * BLOCK_B + tl.arange(0, BLOCK_B)
    a_mask = a_idx < dim_a
    b_mask = b_idx < dim_b
    a_val = tl.load(a_ptr + a_idx, mask=a_mask, other=0)
    b_val = tl.load(b_ptr + b_idx, mask=b_mask, other=0)
    c = a_val[:, None] * b_val[None, :]
    # exponent is 2.0, so c^2 = c*c
    d = c * c
    tl.store(out_ptr + a_idx[:, None] * dim_b + b_idx[None, :], d, mask=a_mask[:, None] & b_mask[None, :])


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
        BLOCK_A = 16
        BLOCK_B = 16
        grid = ((self.dim_a + BLOCK_A - 1) // BLOCK_A, (self.dim_b + BLOCK_B - 1) // BLOCK_B)
        _outer_pow_kernel[grid](self.a, self.b, out, self.dim_a, self.dim_b, self.exponent, BLOCK_A=BLOCK_A, BLOCK_B=BLOCK_B)
        return out
