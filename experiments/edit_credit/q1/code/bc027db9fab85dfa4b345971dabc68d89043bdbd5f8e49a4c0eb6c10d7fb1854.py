import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_logical_or_kernel(
    X, OUT,
    sqrt_dim, logical_or_dim, input_dim,
    BLOCK_N: tl.constexpr,
):
    row0 = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    # First slice: columns [0, sqrt_dim). sqrt applied elementwise.
    idx_a = offs_n
    # Second slice: columns [sqrt_dim, sqrt_dim + logical_or_dim).
    idx_b = sqrt_dim + offs_n
    a_val = tl.sqrt(tl.load(X + row0 * input_dim + idx_a))
    b_val = tl.load(X + row0 * input_dim + idx_b)
    # torch.logical_or on float tensors: result keeps float dtype, 1.0 where
    # either operand is nonzero, 0.0 otherwise.
    res = tl.where((a_val != 0) | (b_val != 0), 1.0, 0.0).to(OUT.dtype.element_ty)
    tl.store(OUT + row0 * logical_or_dim + offs_n, res)


class ModelNew(nn.Module):
    def __init__(self, input_dim, sqrt_dim, logical_or_dim):
        super().__init__()
        self.input_dim = input_dim
        self.sqrt_dim = sqrt_dim
        self.logical_or_dim = logical_or_dim

    def forward(self, x):
        batch_size = x.shape[0]
        sqrt_dim = self.sqrt_dim
        logical_or_dim = self.logical_or_dim
        input_dim = self.input_dim

        out = torch.empty((batch_size, logical_or_dim), device=x.device, dtype=x.dtype)

        # logical_or_dim is a positive compile-time-known dim; pad to a power of two.
        BLOCK_N = 1
        while BLOCK_N < logical_or_dim:
            BLOCK_N *= 2
        _sqrt_logical_or_kernel[(batch_size,)](
            x, out,
            sqrt_dim, logical_or_dim, input_dim,
            BLOCK_N=BLOCK_N,
        )
        return out
