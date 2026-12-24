import torch
import triton
import triton.language as tl


@triton.jit
def _add_dist_kernel(x_ptr, vector_ptr, scalar_ptr, partial_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.load(vector_ptr + offs, mask=mask, other=0.0)
    s = tl.load(scalar_ptr)
    diff = (x + v) - s
    tl.store(partial_ptr + pid, tl.sum(diff * diff, axis=0))


class ModelNew(torch.nn.Module):
    def __init__(self, vector_dim, scalar_value):
        super().__init__()
        self.vector = torch.nn.Parameter(torch.randn(vector_dim))
        self.scalar = torch.nn.Parameter(torch.tensor(scalar_value))

    def forward(self, x):
        n = x.numel()
        BLOCK = 64
        grid = (triton.cdiv(n, BLOCK),)
        partial = torch.empty(grid[0], device=x.device, dtype=x.dtype)
        _add_dist_kernel[grid](x, self.vector, self.scalar, partial, n, BLOCK=BLOCK)
        return torch.sqrt(torch.sum(partial))
