import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(x_ptr, out_ptr, in_h, in_w, pad_left, pad_top, rounding_divisor, BLOCK: tl.constexpr):
    # output dims
    out_h = in_h + 2 * pad_top
    out_w = in_w + 2 * pad_left
    total = out_h * out_w
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    # each program handles a contiguous chunk of the flattened output
    chunk = (total + num - 1) // num
    start = pid * chunk
    end = tl.minimum(start + chunk, total)
    for off in range(start, end, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < end
        # map flat output index to (oh, ow)
        oh = idx // out_w
        ow = idx % out_w
        # source coords
        ih = oh - pad_top
        iw = ow - pad_left
        valid = (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w)
        # input flat index (batch, channel, h, w) -> here we process per (b,c)
        # We handle the full 4D tensor: total includes batch*channel
        # Actually we need to handle batch and channel too.
        # Let's restructure: the kernel processes the full tensor.
        # For simplicity, we compute per-element.
        # idx ranges over batch*channel*out_h*out_w
        b = idx // (out_h * out_w)
        rem = idx % (out_h * out_w)
        oh = rem // out_w
        ow = rem % out_w
        ih = oh - pad_top
        iw = ow - pad_left
        valid = (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w)
        in_idx = (b * in_h + ih) * in_w + iw
        val = tl.load(x_ptr + in_idx, mask=valid & mask, other=0.0)
        rounded = tl.round(val / rounding_divisor) * rounding_divisor
        tl.store(out_ptr + idx, rounded, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = pad_width
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        x = x.contiguous()
        batch, channels, in_h, in_w = x.shape
        pad_left, pad_right, pad_top, pad_bottom = self.pad_width
        out_h = in_h + pad_top + pad_bottom
        out_w = in_w + pad_left + pad_right
        out = torch.empty((batch, channels, out_h, out_w), dtype=x.dtype, device=x.device)
        total = batch * channels * out_h * out_w
        BLOCK = 4096
        grid = (256,)
        _pad_round_kernel[grid](
            x, out, in_h, in_w, pad_left, pad_top, self.rounding_divisor,
            BLOCK=BLOCK,
        )
        return out
