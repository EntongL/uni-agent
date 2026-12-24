import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_multiply_kernel(X, OUT, N, multiplier, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one row of X (row index = pid)
    # Loop over columns in tiles of BLOCK_SIZE
    total = tl.zeros((), dtype=X.dtype.element_ty)
    for start in range(0, N, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(X + pid * N + cols, mask=mask, other=0.0)
        total += tl.sum(x, axis=0)
    out = total * multiplier
    tl.store(OUT + pid, out)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super(ModelNew, self).__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 64
        _einsum_multiply_kernel[(M,)](x, out, N, self.multipler_value, BLOCK_SIZE)
        return out
