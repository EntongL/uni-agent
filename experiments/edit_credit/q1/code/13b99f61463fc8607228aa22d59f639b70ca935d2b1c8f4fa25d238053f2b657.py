import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_stack_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # expm1(x) = exp(x) - 1
    e = tl.exp(x) - 1.0
    tl.store(y_ptr + offs, e, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _expm1_stack_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
