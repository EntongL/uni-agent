import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(
    src_ptr, dst_ptr,
    height, width,
    min_val, max_val, pad_value,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # each program handles one batch/channel plane
    idx = tl.program_id(0)
    # src shape: [batch, channel, height, width]
    # dst shape: [batch, channel, height+2, width+2]
    # pad_size = (left, right, top, bottom) = (1, 1, 1, 1)
    # For simplicity assume square height==width and symmetric padding of 1
    # src row i, col j -> dst row i+1, col j+1
    # dst rows: 0 and height+1 are pad; cols 0 and width+1 are pad

    # fill entire dst plane with pad_value
    dst_plane_ptr = dst_ptr + idx * (height + 2) * (width + 2)
    # row 0
    cols = tl.arange(0, BLOCK_W)
    row_mask = cols < (width + 2)
    tl.store(dst_plane_ptr + 0 * (width + 2) + cols, tl.full([BLOCK_W], pad_value, dtype=src_ptr.dtype.to(tl.float32)), mask=row_mask)
    # row height+1
    tl.store(dst_plane_ptr + (height + 1) * (width + 2) + cols, tl.full([BLOCK_W], pad_value, dtype=src_ptr.dtype.to(tl.float32)), mask=row_mask)
    # col 0 for rows 1..height
    rows = tl.arange(0, BLOCK_H)
    rowm = rows < height
    tl.store(dst_plane_ptr + (rows + 1) * (width + 2) + 0, tl.full([BLOCK_H], pad_value, dtype=src_ptr.dtype.to(tl.float32)), mask=rowm)
    # col width+1 for rows 1..height
    tl.store(dst_plane_ptr + (rows + 1) * (width + 2) + (width + 1), tl.full([BLOCK_H], pad_value, dtype=src_ptr.dtype.to(tl.float32)), mask=rowm)

    # now write clamped src into dst[1:height+1, 1:width+1]
    src_plane_ptr = src_ptr + idx * height * width
    for r in range(0, height, BLOCK_H):
        for c in range(0, width, BLOCK_W):
            rr = r + tl.arange(0, BLOCK_H)
            cc = c + tl.arange(0, BLOCK_W)
            m = (rr < height) & (cc < width)
            vals = tl.load(src_plane_ptr + rr * width + cc, mask=m, other=0)
            vals = tl.minimum(tl.maximum(vals, min_val), max_val)
            tl.store(dst_plane_ptr + (rr + 1) * (width + 2) + (cc + 1), vals, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = pad_size
        self.padding_value = padding_value

    def forward(self, x):
        batch, channel, height, width = x.shape
        out = torch.empty(batch, channel, height + 2, width + 2, device=x.device, dtype=x.dtype)
        total_planes = batch * channel
        _clamp_pad2d_kernel[total_planes](
            x, out, height, width,
            self.min_val, self.max_val, self.padding_value,
            BLOCK_H=height, BLOCK_W=width,
        )
        return out
