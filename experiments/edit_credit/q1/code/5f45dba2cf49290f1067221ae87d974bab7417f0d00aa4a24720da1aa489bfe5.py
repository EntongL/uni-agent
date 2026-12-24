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
    #   x, _ = torch.sort(x, dim=0)  # ascending sort along rows
    # and returns the sorted tensor.
    #
    # Each program handles one column c.  It loads the whole column (R values),
    # computes the inclusive prefix sum along the row axis with tl.cumsum, then
    # sorts the R values ascending with tl.sort and stores the result.
    c = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < R
    col = tl.load(X + offs * C + c, mask=mask, other=0.0)
    # Inclusive prefix sum along the row axis (dim 0).  Masked lanes are 0 and
    # never contribute to the running sum, so the valid lanes match torch.cumsum.
    cs = tl.cumsum(col, 0)
    # Ascending sort along the row axis.  Masked lanes carry +inf so they sort
    # to the tail and never displace a valid value.
    cs = tl.where(mask, cs, float("inf"))
    s = tl.sort(cs, 0)
    tl.store(Y + offs * C + c, s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.contiguous()
        R, C = x2.shape
        y = torch.empty((R, C), dtype=x2.dtype, device=x2.device)
        BLOCK_SIZE = triton.next_power_of_2(max(R, 1))
        grid = (C,)
        _cumsum_sort_kernel[grid](x2, y, R, C, BLOCK_SIZE=BLOCK_SIZE)
        return y
