import torch
import triton
import triton.language as tl


@triton.jit
def _div_remainder_kernel(x_ptr, out_ptr, denominator, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = x / denominator
    result = result - 2 * tl.floor(result / 2)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, denominator):
        super(ModelNew, self).__init__()
        self.denominator = denominator

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _div_remainder_kernel[grid](x, out, self.denominator, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
