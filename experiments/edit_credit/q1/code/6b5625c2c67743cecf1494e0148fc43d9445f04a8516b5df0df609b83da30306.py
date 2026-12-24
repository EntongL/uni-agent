import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_clamp_kernel(x_ptr, out_ptr, rows, row_stride, BLOCK: tl.constexpr):
    col = tl.program_id(0)
    # Inclusive prefix sum along dim 0 (length `rows`) for this column,
    # computed in tiles of BLOCK with a running carry so it works for any
    # axis length, then clamped to [0, 1].
    carry = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for start in range(0, rows, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < rows
        x = tl.load(x_ptr + col * row_stride + offs, mask=mask, other=0.0)
        # inclusive prefix within this tile
        lower = tl.arange(0, BLOCK)[:, None] <= tl.arange(0, BLOCK)[None, :]
        tile_prefix = tl.sum(tl.where(lower, x[None, :], 0.0), axis=1)
        c = carry + tile_prefix
        c = tl.minimum(tl.maximum(c, 0.0), 1.0)
        tl.store(out_ptr + col * row_stride + offs, c, mask=mask)
        # carry = sum of the raw (unclamped) tile values
        carry += tl.sum(x, axis=0)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.zeros_like(x)
        rows = x.shape[0]
        row_stride = x.stride(0)
        BLOCK = 128
        grid = (x.shape[1],)
        _cumsum_clamp_kernel[grid](x, out, rows, row_stride, BLOCK=BLOCK)
        return out
