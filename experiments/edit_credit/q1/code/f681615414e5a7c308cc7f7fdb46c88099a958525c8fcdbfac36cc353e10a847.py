import torch
import triton
import triton.language as tl


@triton.jit
def _floor_stack_kernel(x_ptr, out_ptr, N, DIM, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + offs, mask=mask)
    vals = tl.floor(vals)
    for d in tl.range(0, DIM):
        tl.store(out_ptr + offs * DIM + d, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_size):
        super(ModelNew, self).__init__()
        self.dim_size = dim_size

    def forward(self, x):
        out = torch.empty((x.shape[0], self.dim_size), device=x.device, dtype=x.dtype)
        N = x.shape[0]
        BLOCK = 128
        grid = ((N + BLOCK - 1) // BLOCK,)
        _floor_stack_kernel[grid](x, out, N, self.dim_size, BLOCK=BLOCK)
        return out
