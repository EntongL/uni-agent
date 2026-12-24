import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_kernel(x_ptr, y_ptr, out_ptr, n_elements, block_size: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * block_size
    mask = offset + tl.arange(0, block_size) < n_elements
    x = tl.load(x_ptr + offset + tl.arange(0, block_size), mask=mask)
    y = tl.load(y_ptr + offset + tl.arange(0, block_size), mask=mask)
    result = tl.maximum(x, y)
    tl.store(out_ptr + offset + tl.arange(0, block_size), result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        block_size = 1024
        grid = (triton.cdiv(n_elements, block_size),)
        _maximum_kernel[grid](x, y, out, n_elements, block_size=block_size)
        return out
