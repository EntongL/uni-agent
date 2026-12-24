import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_dim0_kernel(X, Y,
                        R, C,
                        BLOCK_SIZE: tl.constexpr):
    # X is contiguous (R, C).  Compute Y[r, c] = sum_{i<=r} X[i, c] for every
    # column c.  Each program owns one column and walks down the rows in
    # ascending order with a scalar running carry, so the result is exactly the
    # sequential prefix sum (no float re-association).
    c = tl.program_id(0)
    carry = tl.zeros((), dtype=X.dtype.element_ty)
    for r in range(0, R):
        x = tl.load(X + r * C + c)
        carry += x
        tl.store(Y + r * C + c, carry)


@triton.jit
def _cumsum_dim1_kernel(X, Y,
                        R, C,
                        BLOCK_SIZE: tl.constexpr):
    # X is contiguous (R, C).  Compute Y[r, c] = sum_{j<=c} X[r, j] for every
    # row r.  Each program owns one row and walks across the columns in
    # ascending order with a scalar running carry, so the result is exactly the
    # sequential prefix sum (no float re-association).
    r = tl.program_id(0)
    carry = tl.zeros((), dtype=X.dtype.element_ty)
    for c in range(0, C):
        x = tl.load(X + r * C + c)
        carry += x
        tl.store(Y + r * C + c, carry)


class ModelNew(nn.Module):
    def __init__(self, input_size, cumsum_dim):
        super().__init__()
        self.cumsum_dim = cumsum_dim

    def forward(self, x):
        x2 = x.contiguous()
        R, C = x2.shape
        y = torch.empty_like(x2)
        BLOCK_SIZE = 1
        if self.cumsum_dim == 0:
            grid = (C,)
            _cumsum_dim0_kernel[grid](x2, y, R, C, BLOCK_SIZE=BLOCK_SIZE)
        else:
            grid = (R,)
            _cumsum_dim1_kernel[grid](x2, y, R, C, BLOCK_SIZE=BLOCK_SIZE)
        return y
