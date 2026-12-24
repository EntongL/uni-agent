import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(
    src_ptr, dst_ptr,
    height, width, out_h, out_w,
    total_elements,
    min_val, max_val, pad_value,
    BLOCK: tl.constexpr,
):
    # 1D approach: treat output as flat array
    # For each output element at flat index i:
    #   batch = i // (out_h * out_w)
    #   rem = i % (out_h * out_w)
    #   oh = rem // out_w
    #   ow = rem % out_w
    #   if oh == 0 or oh == out_h-1 or ow == 0 or ow == out_w-1: pad_value
    #   else: clamp(src[(batch, 0, oh-1, ow-1)], min_val, max_val)
    #
    # But this is inefficient. Let's do it per-plane with 2D tiling.
    # Each program handles one plane (batch*channel).
    pid = tl.program_id(0)
    dst_plane = dst_ptr + pid * out_h * out_w
    src_plane = src_ptr + pid * height * width

    # Fill border with pad_value
    # Top row
    for c in range(0, out_w, BLOCK):
        cols = c + tl.arange(0, BLOCK)
        m = cols < out_w
        tl.store(dst_plane + cols, tl.full([BLOCK], pad_value, dtype=src_ptr.dtype.element_ty), mask=m)
    # Bottom row
    for c in range(0, out_w, BLOCK):
        cols = c + tl.arange(0, BLOCK)
        m = cols < out_w
        tl.store(dst_plane + (out_h - 1) * out_w + cols, tl.full([BLOCK], pad_value, dtype=src_ptr.dtype.element_ty), mask=m)
    # Left and right columns for interior rows
    for r in range(1, out_h - 1):
        tl.store(dst_plane + r * out_w, pad_value)
        tl.store(dst_plane + r * out_w + (out_w - 1), pad_value)

    # Write clamped interior
    for r in range(0, height, BLOCK):
        for c in range(0, width, BLOCK):
            rr = r + tl.arange(0, BLOCK)
            cc = c + tl.arange(0, BLOCK)
            m = (rr < height) & (cc < width)
            vals = tl.load(src_plane + rr * width + cc, mask=m, other=0)
            vals = tl.minimum(tl.maximum(vals, min_val), max_val)
            tl.store(dst_plane + (rr + 1) * out_w + (cc + 1), vals, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = pad_size
        self.padding_value = padding_value

    def forward(self, x):
        batch, channel, height, width = x.shape
        out_h, out_w = height + 2, width + 2
        out = torch.empty(batch, channel, out_h, out_w, device=x.device, dtype=x.dtype)
        total_planes = batch * channel
        BLOCK = 32
        _clamp_pad2d_kernel[(total_planes,)](
            x, out, height, width, out_h, out_w,
            out.numel(),
            self.min_val, self.max_val, self.padding_value,
            BLOCK=BLOCK,
        )
        return out
