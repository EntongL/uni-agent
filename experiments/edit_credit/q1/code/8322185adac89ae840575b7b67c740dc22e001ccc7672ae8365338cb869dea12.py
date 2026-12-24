import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_sort_kernel(X, Y,
                        R, C,
                        BLOCK_SIZE: tl.constexpr):
    # X is a contiguous (R, C) tensor.  The reference computes
    #   x = torch.cumsum(x, dim=0)   # inclusive prefix sum along rows
    #   x, _ = torch.sort(x, dim=0)  # ascending, stable sort along rows
    # and returns the sorted tensor.
    #
    # Each program handles one column c.  It loads the whole column (R values),
    # computes the inclusive prefix sum along the row axis with tl.cumsum, then
    # performs a deterministic stable ascending sort along the row axis and
    # stores the result.
    c = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < R
    col = tl.load(X + offs * C + c, mask=mask, other=0.0)
    # Inclusive prefix sum along the row axis (dim 0).  Masked lanes are 0 and
    # never contribute to the running sum, so the valid lanes match torch.cumsum.
    cs = tl.cumsum(col, 0)
    # Deterministic stable ascending sort along the row axis.  For each element
    # i, its rank = (# elements strictly smaller) + (# earlier elements equal).
    # The rank is unique in [0, R), so the value at output position r is the
    # element whose rank equals r.  This reproduces torch.sort's stable order
    # exactly (ties keep their original row order) and is fully deterministic.
    # Masked lanes carry +inf so they sort to the tail and never displace a
    # valid value.
    cs = tl.where(mask, cs, float("inf"))
    i = offs[:, None]
    j = offs[None, :]
    a = cs[:, None]
    b = cs[None, :]
    rank = tl.sum((b < a).to(tl.int32) + ((b == a) & (j < i)).to(tl.int32), 1)
    out = tl.sum(tl.where(rank[:, None] == offs[None, :], cs[:, None], 0.0), 1)
    tl.store(Y + offs * C + c, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        R = x.shape[0]
        C = x.shape[1]
        y = torch.empty((R, C), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(max(R, 1))
        grid = (C,)
        _cumsum_sort_kernel[grid](x, y, R, C, BLOCK_SIZE=BLOCK_SIZE)
        return y
