import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_multiply_kernel(x_ptr, t1_ptr, t2_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    t1 = tl.load(t1_ptr + offs, mask=mask)
    t2 = tl.load(t2_ptr + offs, mask=mask)
    result = tl.maximum(x, t1) * t2
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape1, shape2):
        super(ModelNew, self).__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(shape1))
        self.tensor2 = torch.nn.Parameter(torch.randn(shape2))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _maximum_multiply_kernel[grid](
            x, self.tensor1, self.tensor2, out, n_elements, BLOCK=BLOCK
        )
        return out
