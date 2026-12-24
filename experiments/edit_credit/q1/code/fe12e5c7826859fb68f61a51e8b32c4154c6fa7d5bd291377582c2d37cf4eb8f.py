import torch
import triton
import triton.language as tl


@triton.jit
def _logical_or_erf_kernel(a_ptr, b_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    logical_or = (a != 0) | (b != 0)
    x = tl.where(logical_or, 1.0, 0.0)
    result = tl.erf(x)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape_a, shape_b):
        super(ModelNew, self).__init__()
        self.a = torch.nn.Parameter(torch.randn(*shape_a))
        self.b = torch.nn.Parameter(torch.randn(*shape_b))

    def forward(self, x):
        out = torch.empty_like(self.a)
        n_elements = self.a.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _logical_or_erf_kernel[grid](self.a, self.b, out, n_elements, BLOCK=BLOCK)
        return out
