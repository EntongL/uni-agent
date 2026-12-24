import torch
import triton
import triton.language as tl


@triton.jit
def _add_dist_kernel(x_ptr, vector_ptr, scalar_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.load(vector_ptr + offs, mask=mask, other=0.0)
    added = x + v
    s = tl.load(scalar_ptr)
    q = tl.sum(added * added)
    ss = tl.sum(added)
    n_f = tl.cast(n, tl.float32)
    dist = tl.sqrt(q - 2.0 * s * ss + n_f * s * s)
    tl.store(out_ptr, dist)


class ModelNew(torch.nn.Module):
    def __init__(self, vector_dim, scalar_value):
        super().__init__()
        self.vector = torch.nn.Parameter(torch.randn(vector_dim))
        self.scalar = torch.nn.Parameter(torch.tensor(scalar_value))

    def forward(self, x):
        n = x.shape[0]
        out = torch.empty((), dtype=x.dtype, device=x.device)
        _add_dist_kernel[(1,)](x, self.vector, self.scalar, out, n, BLOCK=128)
        return out
