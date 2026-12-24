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


def _compute_rows(x, new_shape):
    """Number of dim-0 rows after torch.reshape(x, new_shape)."""
    known = []
    neg_idx = -1
    for i, d in enumerate(new_shape):
        if d < 0:
            neg_idx = i
        else:
            known.append(int(d))
    if neg_idx >= 0:
        rest = 1
        for i, d in enumerate(new_shape):
            if i != neg_idx:
                rest *= d
        total = x.numel()
        if rest == 0:
            return 0
        return total // rest
    return known[0] if known else 1


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        rows = _compute_rows(x, self.new_shape)
        dev = x.device
        out = torch.empty(rows, device=dev, dtype=x.dtype)
        x2d = x.reshape(rows, -1)
        ncols = x2d.shape[1]
        BLOCK = triton.next_power_of_2(max(1, ncols))
        if rows > 0 and ncols > 0:
            _nansum_last_kernel[(rows,)](x2d, out, ncols, BLOCK_SIZE=BLOCK)
        return out
