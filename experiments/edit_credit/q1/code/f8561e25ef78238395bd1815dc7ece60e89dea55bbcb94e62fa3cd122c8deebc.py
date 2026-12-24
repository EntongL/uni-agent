import torch
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_kernel(
    x_ptr,
    out_ptr,
    R,          # size of dim 0 (cumsum axis)
    C,          # number of trailing columns (product of dims[1:])
    ROW_BLOCK: tl.constexpr,
):
    j = tl.program_id(0)  # column index over trailing dims

    # Each program owns one trailing column j and performs an inclusive
    # scan down dim 0:  out[i, j] = sum_{k<=i} cos(x[k, j]).
    # Tile over rows with ROW_BLOCK-wide vectors, carrying a scalar
    # running accumulator (prefix sum) across tiles.
    carry = tl.zeros((), dtype=x_ptr.dtype.element_ty)

    for i0 in tl.range(0, R, ROW_BLOCK):
        offs = i0 + tl.arange(0, ROW_BLOCK)
        mask = offs < R
        ptr = x_ptr + offs * C + j
        vals = tl.load(ptr, mask=mask, other=0.0)
        cvals = tl.cos(vals)
        tile_scan = tl.cumsum(cvals, 0)
        out_vals = tile_scan + carry
        optr = out_ptr + offs * C + j
        tl.store(optr, out_vals, mask=mask)
        carry += tl.sum(cvals, 0)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        R = int(x.shape[0])
        C = int(x.numel() // R)
        out = torch.empty_like(x)
        _cos_cumsum_kernel[(C,)](
            x, out, R, C, ROW_BLOCK=16
        )
        return out
