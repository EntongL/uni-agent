import torch
import triton
import triton.language as tl


@triton.jit
def _flip_clip_kernel(x_ptr, out_ptr, total_elements):
    # Each program handles a contiguous tile of the output.
    # Output is flip of input on dims [0,1], then clipped to [-1, 1].
    # Input shape: (2, 3, 4, 5), total = 120
    # flip on dim 0 and dim 1:
    #   out[i0, i1, i2, i3] = in[1-i0, 2-i1, i2, i3]
    # We compute the flattened index mapping.
    # in flat index for (j0, j1, i2, i3) = ((j0 * 3 + j1) * 4 + i2) * 5 + i3
    # out flat index for (i0, i1, i2, i3) = ((i0 * 3 + i1) * 4 + i2) * 5 + i3
    # So out_flat = ((i0*3+i1)*4+i2)*5+i3, and we need in at (1-i0, 2-i1, i2, i3)
    # in_flat = (((1-i0)*3 + (2-i1))*4 + i2)*5 + i3

    pid = tl.program_id(0)
    TILE = 64
    offset = pid * TILE + tl.arange(0, TILE)
    mask = offset < total_elements

    # out flat index -> (i0, i1, i2, i3)
    i3 = offset % 5
    tmp = offset // 5
    i2 = tmp % 4
    tmp = tmp // 4
    i1 = tmp % 3
    i0 = tmp // 3

    # in indices: (1-i0, 2-i1, i2, i3)
    j0 = 1 - i0
    j1 = 2 - i1
    in_flat = ((j0 * 3 + j1) * 4 + i2) * 5 + i3

    vals = tl.load(x_ptr + in_flat, mask=mask, other=0.0)
    vals = tl.minimum(tl.maximum(vals, -1.0), 1.0)
    tl.store(out_ptr + offset, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        total_elements = x.numel()
        grid = (1,)
        _flip_clip_kernel[grid](x, out, total_elements)
        return out
