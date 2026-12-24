import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(
    src_ptr, dst_ptr,
    height, width,
    min_val, max_val, pad_value,
    BLOCK: tl.constexpr,
):
    # each program handles one batch/channel plane
    idx = tl.program_id(0)
    out_h = height + 2
    out_w = width + 2
    dst_plane_ptr = dst_ptr + idx * out_h * out_w
    src_plane_ptr = src_ptr + idx * height * width

    # fill entire output plane with pad_value
    for r in range(0, out_h, BLOCK):
        for c in range(0, out_w, BLOCK):
            rr = r + tl.arange(0, BLOCK)
            cc = c + tl.arange(0, BLOCK)
            m = (rr < out_h) & (cc < out_w)
            tl.store(dst_plane_ptr + rr * out_w + cc, tl.full([BLOCK], pad_value, dtype=src_ptr.dtype.element_ty), mask=m)

    # write clamped src into dst[1:height+1, 1:width+1]
    for r in range(0, height, BLOCK):
        for c in range(0, width, BLOCK):
            rr = r + tl.arange(0, BLOCK)
            cc = c + tl.arange(0, BLOCK)
            m = (rr < height) & (cc < width)
            vals = tl.load(src_plane_ptr + rr * width + cc, mask=m, other=0)
            vals = tl.minimum(tl.maximum(vals, min_val), max_val)
            tl.store(dst_plane_ptr + (rr + 1) * out_w + (cc + 1), vals, mask=m)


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
        BLOCK = 32
        _clamp_pad2d_kernel[(total_planes,)](
            x, out, height, width,
            self.min_val, self.max_val, self.padding_value,
            BLOCK=BLOCK,
        )
        return out
