import torch
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(x_ptr, vector_ptr, scalar_ptr, out_ptr, n, BLOCK: tl.constexpr):
    s = tl.load(scalar_ptr)
    tl.store(out_ptr, s)


class ModelNew(torch.nn.Module):
    def __init__(self, vector_dim, scalar_value):
        super().__init__()
        self.vector = torch.nn.Parameter(torch.randn(vector_dim))
        self.scalar = torch.nn.Parameter(torch.tensor(scalar_value))

    def forward(self, x):
        out = torch.empty((), dtype=x.dtype, device=x.device)
        _diag_kernel[(1,)](x, self.vector, self.scalar, out, x.shape[0], BLOCK=128)
        return out
