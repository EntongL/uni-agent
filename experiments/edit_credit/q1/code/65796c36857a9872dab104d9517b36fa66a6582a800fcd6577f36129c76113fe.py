import torch
import triton
import triton.language as tl


@triton.jit
def _add_kernel(x_ptr, vector_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    v = tl.load(vector_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + v, mask=mask)


@triton.jit
def _dist_kernel(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    diff = a - b
    dist = tl.sqrt(tl.sum(diff * diff))
    tl.store(out_ptr, dist)


class ModelNew(torch.nn.Module):
    def __init__(self, vector_dim, scalar_value):
        super().__init__()
        self.vector = torch.nn.Parameter(torch.randn(vector_dim))
        self.scalar = torch.nn.Parameter(torch.tensor(scalar_value))

    def forward(self, x):
        n = x.shape[0]
        added = torch.empty_like(x)
        _add_kernel[(1,)](x, self.vector, added, n, BLOCK=128)
        out = torch.empty((), dtype=x.dtype, device=x.device)
        _dist_kernel[(1,)](added, self.scalar, out, n, BLOCK=128)
        return out
