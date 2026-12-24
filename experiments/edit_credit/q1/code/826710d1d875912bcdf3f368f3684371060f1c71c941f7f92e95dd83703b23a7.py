import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nansum_kernel(
    x_ptr,
    out_ptr,
    rows,
    cols,
    repeats,
    BLOCK: tl.constexpr,
):
    # out[d] = sum over all output rows of the repeat_interleave result.
    # Each input row r contributes repeats copies of x[r, d], so:
    #   out[d] = repeats * sum_{r=0}^{rows-1} x[r, d]
    col = tl.program_id(0)
    if col < cols:
        acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
        for r in range(0, rows):
            row_mask = r < rows
            v = tl.load(x_ptr + r * cols + col, mask=row_mask, other=0.0)
            acc += v
        result = acc.sum() * repeats
        tl.store(out_ptr + col, result)


def _repeat_interleave_nansum(x, repeats, dim):
    rows, cols = x.shape
    out = torch.empty((cols,), dtype=x.dtype, device=x.device)
    grid = (cols,)
    BLOCK = 16
    _repeat_interleave_nansum_kernel[grid](
        x, out, rows, cols, repeats, BLOCK=BLOCK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, repeats, dim):
        super(ModelNew, self).__init__()
        self.repeats = int(repeats)
        self.dim = int(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _repeat_interleave_nansum(x, self.repeats, self.dim)
