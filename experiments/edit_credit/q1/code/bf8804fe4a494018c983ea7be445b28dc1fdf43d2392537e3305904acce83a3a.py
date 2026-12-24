import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_prod_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    vals = tl.load(x_ptr + row * cols + offs, mask=mask, other=1.0)
    vals = tl.ceil(vals)
    result = tl.prod(vals, axis=0)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty((rows, 1), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(cols)
        _ceil_prod_kernel[(rows,)](x, out, cols, BLOCK=BLOCK)
        return out
