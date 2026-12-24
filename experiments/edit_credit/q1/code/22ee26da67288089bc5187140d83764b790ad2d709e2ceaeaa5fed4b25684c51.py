import torch
import triton
import triton.language as tl


@triton.jit
def _where_kernel(x_ptr, cond_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    c = tl.load(cond_ptr + offs, mask=mask, other=0)
    result = tl.where(c, x, x * 0.5)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, condition):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.condition = condition

    def forward(self, x, condition):
        x = torch.detach(x)
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _where_kernel[grid](x, condition, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
