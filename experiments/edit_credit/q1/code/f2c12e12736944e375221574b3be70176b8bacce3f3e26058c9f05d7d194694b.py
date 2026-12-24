import torch
import triton
import triton.language as tl


@triton.jit
def _floor_stack_kernel(x_ptr, out_ptr, n, dim_size, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.floor(x)
    for j in tl.range(0, dim_size):
        out_offs = (offs * dim_size + j)
        tl.store(out_ptr + out_offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_size):
        super(ModelNew, self).__init__()
        self.dim_size = dim_size

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty((x.shape[0], self.dim_size), dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = ((n + BLOCK - 1) // BLOCK,)
        _floor_stack_kernel[grid](x, out, n, self.dim_size, BLOCK=BLOCK)
        return out
