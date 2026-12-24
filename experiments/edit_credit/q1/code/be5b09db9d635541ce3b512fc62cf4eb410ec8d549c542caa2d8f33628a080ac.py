import torch
import triton
import triton.language as tl


@triton.jit
def _cos_inclusive_scan_axis0(x_ptr, out_ptr, n_rows, n_cols,
                              block_n: tl.constexpr, block_c: tl.constexpr):
    # Single-program intra-warp inclusive scan of cos(x) along dim 0.
    # Layout row-major [N,C]; torch.cumsum(cos(x),0)[r,c]=sum_{i<r}cos(x[i,c])
    # == intra-warp tl.cumsum(axis=0) of cos over the [N,C] 2D tile.

    rn = tl.arange(0, block_n)
    cn = tl.arange(0, block_c)
    rmask = rn < n_rows
    cmask = cn < n_cols
    m2 = rmask[:, None] & cmask[None, :]

    off = rn[:, None] * n_cols + cn[None, :]
    x2d = tl.load(x_ptr + off, mask=m2, other=0.0)
    c2d = tl.cos(x2d)

    # Inclusive running sum down rows (axis 0) for every column simultaneously.
    out2d = tl.cumsum(c2d, axis=0)

    tl.store(out_ptr + off, out2d, mask=m2)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        out = x.new_empty((n_rows, n_cols))

        block_n = triton.next_power_of_2(n_rows)
        block_c = triton.next_power_of_2(n_cols)
        _cos_inclusive_scan_axis0[(1,)](
            x, out, n_rows, n_cols,
            block_n=block_n, block_c=block_c,
        )
        return out
