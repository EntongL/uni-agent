import torch
import triton
import triton.language as tl


@triton.jit
def _where_kernel(x_ptr, cond_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    c = tl.load(cond_ptr + offsets, mask=mask)
    c = c.to(x.dtype)
    result = tl.where(c != 0, x, x * 0.5)
    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, condition):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.condition = condition

    def forward(self, x, condition):
        x = torch.detach(x)
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _where_kernel[grid](x, condition, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
