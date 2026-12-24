import torch
import triton
import triton.language as tl


@triton.jit
def _add_dist_kernel(x_ptr, vector_ptr, scalar_ptr, out_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    v = tl.load(vector_ptr + offs)
    s = tl.load(scalar_ptr)
    diff = x + v - s
    result = tl.sqrt(tl.sum(diff * diff))
    tl.store(out_ptr, result)


class ModelNew(torch.nn.Module):
    def __init__(self, vector_dim, scalar_value):
        super().__init__()
        self.vector = torch.nn.Parameter(torch.randn(vector_dim))
        self.scalar = torch.nn.Parameter(torch.tensor(scalar_value))
        self._block = 1
        while self._block < vector_dim:
            self._block *= 2

    def forward(self, x):
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _add_dist_kernel[(1,)](x, self.vector, self.scalar, out, BLOCK=self._block)
        return out
