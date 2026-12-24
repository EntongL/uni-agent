import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator:  x = torch.reshape(x, new_shape);  x = torch.nansum(x, dim=1)
#
# For the concrete shape (B, N) -> new_shape (B, -1) -> (B, N) the reshape is a
# no-op.  We still handle the general reshape: reshape to the target shape, then
# take the row-wise (dim=1) NaN-ignoring sum.  The Triton kernel reduces each
# row independently, skipping NaN via the NaN-test  (v == v)  so NaNs do not
# poison the sum exactly like torch.nansum.
# ---------------------------------------------------------------------------
@triton.jit
def _reshape_nansum_kernel(X, OUT, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    # drop NaN (and out-of-range padding): NaN != NaN, so  x == x  is False.
    x = tl.where(x == x, x, 0.0)
    s = tl.sum(x)
    tl.store(OUT + row, s)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        x = torch.reshape(x, self.new_shape)
        ndim = x.dim()
        M = x.numel() // x.shape[1]      # number of rows
        N = x.shape[1]                    # reduce dim = 1
        out = torch.empty(M, device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _reshape_nansum_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        # reshape the reduced result to match torch.nansum(x, dim=1) layout.
        if ndim == 2:
            return out
        out_shape = list(x.shape)
        out_shape.pop(1)
        return out.reshape(out_shape)
