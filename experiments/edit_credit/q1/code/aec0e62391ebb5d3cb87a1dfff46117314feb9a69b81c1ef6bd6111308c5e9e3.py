import torch
import triton
import triton.language as tl


@triton.jit
def _ge_mul_kernel(x_ptr, out_ptr, n_elements, threshold: tl.constexpr, multiplier: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    result = tl.where(x >= threshold, multiplier, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold, multiplier):
        super(ModelNew, self).__init__()
        self.threshold = threshold
        self.multiplier = multiplier

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _ge_mul_kernel[grid](x, out, n, threshold=self.threshold, multiplier=self.multiplier, BLOCK_SIZE=BLOCK_SIZE)
        return out
