import torch
import triton
import triton.language as tl


@triton.jit
def _add_dist_kernel(x_ptr, vector_ptr, scalar_ptr, out_ptr, n, BLOCK: tl.constexpr):
    s = tl.load(scalar_ptr)
    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        v = tl.load(vector_ptr + offs, mask=mask, other=0.0)
        diff = x + v - s
        acc += tl.where(mask, diff * diff, 0.0)
    dist = tl.sqrt(tl.sum(acc))
    tl.store(out_ptr, dist)


class ModelNew(torch.nn.Module):
    def __init__(self, vector_dim, scalar_value):
        super().__init__()
        self.vector = torch.nn.Parameter(torch.randn(vector_dim))
        self.scalar = torch.nn.Parameter(torch.tensor(scalar_value))

    def forward(self, x):
        out = torch.empty((), device=x.device, dtype=x.dtype)
        n = x.numel()
        BLOCK = 256
        _add_dist_kernel[(1,)](x, self.vector, self.scalar, out, n, BLOCK=BLOCK)
        return out
