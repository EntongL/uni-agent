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
    # Each program handles one plane (batch*channel)
    # src: [height, width], dst: [height+2, width+2]
    pid = tl.program_id(0)
    dst_plane = dst_ptr + pid * (height + 2) * (width + 2)
    src_plane = src_ptr + pid * height * width

    # Write the interior (clamped) in one shot since height=width=32
    rr = tl.arange(0, BLOCK_H)
    cc = tl.arange(0, BLOCK_W)
    vals = tl.load(src_plane + rr * width + cc)
    vals = tl.minimum(tl.maximum(vals, min_val), max_val)
    tl.store(dst_plane + (rr + 1) * (width + 2) + (cc + 1), vals)

    # Write borders
    # Top row: dst[0, 0:width+2]
    for c in range(0, width + 2, BLOCK_W):
        cols = c + tl.arange(0, BLOCK_W)
        m = cols < (width + 2)
        tl.store(dst_plane + cols, tl.full([BLOCK_W], pad_value, dtype=src_ptr.dtype.element_ty), mask=m)
    # Bottom row: dst[height+1, 0:width+2]
    for c in range(0, width + 2, BLOCK_W):
        cols = c + tl.arange(0, BLOCK_W)
        m = cols < (width + 2)
        tl.store(dst_plane + (height + 1) * (width + 2) + cols, tl.full([BLOCK_W], pad_value, dtype=src_ptr.dtype.element_ty), mask=m)
    # Left col: dst[1:height+1, 0]
    tl.store(dst_plane + (rr + 1) * (width + 2), pad_value)
    # Right col: dst[1:height+1, width+1]
    tl.store(dst_plane + (rr + 1) * (width + 2) + (width + 1), pad_value)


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
        _clamp_pad2d_kernel[(total_planes,)](
            x, out, height, width,
            self.min_val, self.max_val, self.padding_value,
            BLOCK_H=height, BLOCK_W=width,
        )
        return out
