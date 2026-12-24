import torch
import triton
import triton.language as tl


@triton.jit
def _max_mul_kernel(x_ptr, t1_ptr, t2_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    t1 = tl.load(t1_ptr + offsets, mask=mask)
    t2 = tl.load(t2_ptr + offsets, mask=mask)
    result = tl.maximum(x, t1) * t2
    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape1, shape2):
        super(ModelNew, self).__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(shape1))
        self.tensor2 = torch.nn.Parameter(torch.randn(shape2))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _max_mul_kernel[grid](x, self.tensor1, self.tensor2, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
