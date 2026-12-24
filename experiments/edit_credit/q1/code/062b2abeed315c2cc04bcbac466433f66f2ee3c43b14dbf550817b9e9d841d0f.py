import torch
import triton
import triton.language as tl


@triton.jit
def _amin_minimum_kernel(x_ptr, out_ptr, dim_size: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < dim_size
    x = tl.load(x_ptr + row * dim_size + cols, mask=mask, other=0.0)
    min_val = tl.min(x, axis=0)
    result = tl.minimum(x, min_val)
    tl.store(out_ptr + row * dim_size + cols, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        dim_size = x.shape[self.dim]
        BLOCK = triton.next_power_of_2(dim_size)
        _amin_minimum_kernel[(x.shape[0],)](x, out, dim_size=dim_size, BLOCK=BLOCK)
        return out
