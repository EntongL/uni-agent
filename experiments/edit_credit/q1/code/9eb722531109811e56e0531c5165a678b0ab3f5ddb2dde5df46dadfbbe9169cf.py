import torch
import triton
import triton.language as tl


@triton.jit
def _floor_stack_kernel(x_ptr, out_ptr, n, dim_size, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    vals = tl.load(x_ptr + offs, mask=mask)
    floored = tl.floor(vals)
    # out shape: (n, dim_size), out[i, k] = floored[i] for all k
    for k in range(dim_size):
        tl.store(out_ptr + offs * dim_size + k, floored, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_size):
        super(ModelNew, self).__init__()
        self.dim_size = dim_size

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty((n, self.dim_size), device=x.device, dtype=x.dtype)
        BLOCK = 128
        grid = ((n + BLOCK - 1) // BLOCK,)
        _floor_stack_kernel[grid](x, out, n, self.dim_size, BLOCK=BLOCK)
        return out
