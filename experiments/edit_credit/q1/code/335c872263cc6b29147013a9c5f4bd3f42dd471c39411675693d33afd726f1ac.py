import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _interp_min_kernel(
    x_ptr, out_ptr,
    in_h, in_w, out_h, out_w,
    C,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, channel) plane.
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    in_base = x_ptr + (b * C + c) * in_h * in_w
    out_base = out_ptr + (b * C + c) * out_h * out_w

    # Nearest-neighbor, align_corners=False:
    # src = floor((dst + 0.5) * in_size / out_size)
    scale_h = in_h / out_h
    scale_w = in_w / out_w

    for oy in range(0, out_h, BLOCK):
        oy_off = oy + tl.arange(0, BLOCK)
        oy_mask = oy_off < out_h
        sy = tl.floor((oy_off + 0.5) * scale_h).to(tl.int32)
        sy = tl.minimum(tl.maximum(sy, 0), in_h - 1)

        for ox in range(0, out_w, BLOCK):
            ox_off = ox + tl.arange(0, BLOCK)
            ox_mask = ox_off < out_w
            mask2d = oy_mask[:, None] & ox_mask[None, :]

            sx = tl.floor((ox_off + 0.5) * scale_w).to(tl.int32)
            sx = tl.minimum(tl.maximum(sx, 0), in_w - 1)

            val = tl.load(in_base + sy[:, None] * in_w + sx[None, :], mask=mask2d, other=0.0)
            val = tl.minimum(val, 0.5)

            tl.store(out_base + oy_off[:, None] * out_w + ox_off[None, :], val, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        out_h, out_w = self.size
        x = x.contiguous()
        b, c, in_h, in_w = x.shape
        out = torch.empty((b, c, out_h, out_w), device=x.device, dtype=x.dtype)
        grid = (b * c,)
        _interp_min_kernel[grid](
            x, out, in_h, in_w, out_h, out_w, c,
            BLOCK=32,
        )
        return out
