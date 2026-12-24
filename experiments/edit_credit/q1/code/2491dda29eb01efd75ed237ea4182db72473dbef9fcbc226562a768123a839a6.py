import torch
import triton
import triton.language as tl


@triton.jit
def _add_div_kernel(x_ptr, out_ptr, add_value, div_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = (x + add_value) / div_value
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, add_value, div_value):
        super(ModelNew, self).__init__()
        self.add_value = add_value
        self.div_value = div_value

    def forward(self, x):
        out = torch.empty_like(x)
        x = x.contiguous()
        out = out.contiguous()
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _add_div_kernel[grid](x, out, self.add_value, self.div_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
