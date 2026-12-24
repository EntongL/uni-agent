import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference):
#   x = torch.cos(x)
#   x = torch.cumsum(x, dim=0)
# Input shape: [R, C] (e.g. [100, 1]).  cumsum is taken along dim 0 (rows).
#
# Kernel strategy:
#   Each Triton program owns one column j.  It walks the R rows in tiles of
#   BLOCK_R, applying cos, then performs an inclusive prefix sum across the
#   tile while carrying a running scalar `carry` (the sum of all previous
#   rows) so the tile-local scan chains into the global cumsum along dim 0.
#   Memory layout of x is row-major [R, C] with stride (C, 1); a fixed column
#   j therefore reads/writes strided elements at row*r*C + j.
# ---------------------------------------------------------------------------


@triton.jit
def _cos_cumsum_dim0_kernel(
    x_ptr,
    out_ptr,
    R,          # number of rows (cumsum axis length)
    C,          # number of columns
    BLOCK_R: tl.constexpr,
):
    pid_j = tl.program_id(0)          # one program per column

    base = pid_j                      # column offset within a row (stride 1)

    carry = tl.zeros((), dtype=x_ptr.dtype.element_ty)

    r_start = tl.program_id(0) * 0    # keep compiler honest; rows handled by loop
    r0 = 0
    while r0 < R:
        offs_r = r0 + tl.arange(0, BLOCK_R)
        mask = offs_r < R
        # row-major: element (r, j) at r * C + j
        ptr = x_ptr + offs_r * C + base
        vals = tl.load(ptr, mask=mask, other=0.0)
        cvals = tl.cos(vals)
        # inclusive prefix sum within this tile along the row (r) axis
        tile_cs = tl.cumsum(cvals, axis=0)
        # add the running sum of all prior rows -> global inclusive cumsum
        res = tile_cs + carry
        out_ptr_ = out_ptr + offs_r * C + base
        tl.store(out_ptr_, res, mask=mask)
        # advance carry by the sum of this tile's cos values
        tile_sum = tl.sum(tl.where(mask, cvals, 0.0), axis=0)
        carry = carry + tile_sum
        r0 = r0 + BLOCK_R


def _cos_cumsum(x: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    if x.dim() == 1:
        # treat as [R, 1]
        R = x.shape[0]
        C = 1
        out = torch.empty_like(x).reshape(R, 1)
        x2 = x.reshape(R, 1)
        grid = (1,)
        _cos_cumsum_dim0_kernel[grid](x2, out, R, C, BLOCK_R=64)
        return out.reshape(x.shape)

    R, C = x.shape[0], x.shape[1]
    out = torch.empty_like(x)
    grid = (C,)
    _cos_cumsum_dim0_kernel[grid](x, out, R, C, BLOCK_R=64)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        return _cos_cumsum(x)
