import torch
import triton
import triton.language as tl


@triton.jit
def _add_dist_kernel(x_ptr, vector_ptr, scalar_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    v = tl.load(vector_ptr + offs, mask=mask)
    s = tl.load(scalar_ptr)
    diff = x + v - s
    dist = tl.sqrt(tl.sum(tl.where(mask, diff * diff, 0.0)))
    tl.store(out_ptr, tl.full((1,), dist, dtype=out_ptr.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, vector_dim, scalar_value):
        super().__init__()
        self.vector = torch.nn.Parameter(torch.randn(vector_dim))
        self.scalar = torch.nn.Parameter(torch.tensor(scalar_value))

    def forward(self, x):
        out = torch.empty((), device=x.device, dtype=x.dtype)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _add_dist_kernel[grid](x, self.vector, self.scalar, out, n, BLOCK=BLOCK)
        return out
