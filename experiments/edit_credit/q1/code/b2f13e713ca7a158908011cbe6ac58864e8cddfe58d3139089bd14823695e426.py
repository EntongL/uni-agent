import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_kernel(X, Y,
                   R, C,
                   dim,
                   BLOCK_SIZE: tl.constexpr):
    # X is contiguous (R, C).  Compute the inclusive prefix sum of X along the
    # given axis.  Each program owns one line of the tensor (one column when
    # dim==0, one row when dim==1) and walks that line in ascending order with a
    # scalar running carry, so the result is exactly the sequential prefix sum
    # (no float re-association).  A single kernel handles both axes; the host
    # picks the grid extent accordingly.
    line = tl.program_id(0)
    carry = tl.zeros((), dtype=X.dtype.element_ty)
    if dim == 0:
        # line == column c; walk rows r = 0..R-1, element at X[r, c]
        for i in range(0, R):
            x = tl.load(X + i * C + line)
            carry += x
            tl.store(Y + i * C + line, carry)
    else:
        # line == row r; walk columns c = 0..C-1, element at X[r, c]
        for j in range(0, C):
            x = tl.load(X + line * C + j)
            carry += x
            tl.store(Y + line * C + j, carry)


class ModelNew(nn.Module):
    def __init__(self, input_size, cumsum_dim):
        super().__init__()
        self.cumsum_dim = cumsum_dim

    def forward(self, x):
        x2 = x.contiguous()
        R, C = x2.shape
        y = torch.empty_like(x2)
        dim = int(self.cumsum_dim)
        grid = (C,) if dim == 0 else (R,)
        _cumsum_kernel[grid](x2, y, R, C, dim, BLOCK_SIZE=1)
        return y
