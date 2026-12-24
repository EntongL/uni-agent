import torch
import triton
import triton.language as tl


@triton.jit
def _max_mul_kernel(x_ptr, t1_ptr, t2_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    t1 = tl.load(t1_ptr + offs, mask=mask)
    t2 = tl.load(t2_ptr + offs, mask=mask)
    mx = tl.maximum(x, t1)
    res = mx * t2
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape1, shape2):
        super(ModelNew, self).__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(shape1))
        self.tensor2 = torch.nn.Parameter(torch.randn(shape2))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _max_mul_kernel[grid](x, self.tensor1, self.tensor2, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
