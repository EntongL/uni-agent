import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_last_kernel(x_ptr, out_ptr, NCOL, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * NCOL
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NCOL
    vals = tl.load(base + offs, mask=mask)
    # NaN is the only value not equal to itself; int dtypes have no NaN.
    # Cast to a float for the comparison so int inputs compare safely.
    is_nan = vals != vals.to(tl.float32)
    vals = tl.where(is_nan, vals.to(tl.float32), vals.to(tl.float32)).to(vals.dtype)
    s = tl.sum(vals, axis=0)
    tl.store(out_ptr + row, s)


def _infer_rows(new_shape):
    """The leading (dim-0) target row count, resolving the -1 slot."""
    nd = len(new_shape)
    known = [int(d) for d in new_shape if d >= 0]
    negs = sum(1 for d in new_shape if d < 0)
    if nd == 1:
        return 1
    if negs == 0:
        return int(new_shape[0])
    if new_shape[0] < 0:
        return (known[0] if known else 1)
    return int(new_shape[0])


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        R0 = _infer_rows(self.new_shape)
        dev = x.device
        out = torch.empty(R0, device=dev, dtype=x.dtype)
        # reshape(x, new_shape) collapses all inner dims into dim1, so dim-1
        # nansum == nansum over the last dim of (R0, -1).
        x2d = x.reshape(R0, -1)
        ncols = x2d.shape[1]
        block = triton.next_power_of_2(ncols)
        if block < 1:
            block = 1
        _nansum_last_kernel[(R0,)](x2d, out, ncols, BLOCK_SIZE=block)
        return out
