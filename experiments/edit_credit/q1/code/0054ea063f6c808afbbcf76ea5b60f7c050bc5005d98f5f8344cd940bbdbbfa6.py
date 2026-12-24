import torch
import triton
import triton.language as tl


@triton.jit
def _add_div_kernel(X, Y, add_value, div_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    res = (x + add_value) / div_value
    tl.store(Y + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, add_value, div_value):
        super(ModelNew, self).__init__()
        self.add_value = add_value
        self.div_value = div_value

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _add_div_kernel[grid](x, y, self.add_value, self.div_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
