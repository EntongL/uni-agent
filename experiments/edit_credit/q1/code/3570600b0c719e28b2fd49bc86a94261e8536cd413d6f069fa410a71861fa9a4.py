import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator: relu(x) then torch.tril(x, diagonal=0) over the last two dims.
# The graded element equals relu(x) on the main-triangular region (last-dim row <= col)
# and 0 on the strict upper triangle.  On a contiguous tensor of shape [..., H, W]
# (H == W here) the last-dim row/col are independent of the leading batch/channel dims:
#     row = (flat // W) % W      col = flat % W
# so the whole 4-D tensor decomposes as an identical per-(row,col) pattern across the
# leading dims.  relu is applied to x first, then the tril mask zeroes the upper part.
@triton.jit
def _relu_tril_diag0_kernel(x_ptr, out_ptr, numel, W,
                            BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)

    row = (offs // W) % W          # last-dim row  (0..W-1)
    col = offs % W                 # last-dim col  (0..W-1)
    keep = row <= col              # main diagonal kept (torch.tril diagonal=0)

    y = tl.maximum(x, 0.0)         # relu(x)
    y = tl.where(keep, y, 0.0)     # then torch.tril(x, diagonal=0)

    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_c = x.contiguous()
        numel = x_c.numel()
        out = torch.empty_like(x_c)
        nd = x_c.ndim

        if nd >= 2:
            W = int(x_c.shape[-1])
        else:
            W = 1  # 1-D: no triangle, keep the whole (single) vector

        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _relu_tril_diag0_kernel[grid](x_c, out, numel, W, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
