import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(x_ptr, out_ptr, batch, channels, in_h, in_w,
                       pad_left, pad_top, rounding_divisor, BLOCK: tl.constexpr):
    out_h = in_h + 2 * pad_top
    out_w = in_w + 2 * pad_left
    total = batch * channels * out_h * out_w
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    chunk = (total + num - 1) // num
    start = pid * chunk
    end = tl.minimum(start + chunk, total)
    for off in range(start, end, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < end
        bc = idx // (out_h * out_w)
        rem = idx % (out_h * out_w)
        oh = rem // out_w
        ow = rem % out_w
        ih = oh - pad_top
        iw = ow - pad_left
        valid = (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w) & mask
        in_idx = (bc * in_h + ih) * in_w + iw
        val = tl.load(x_ptr + in_idx, mask=valid, other=0.0)
        # torch.round is round-half-to-even (banker's rounding)
        scaled = val / rounding_divisor
        floored = tl.floor(scaled)
        frac = scaled - floored
        # round half to even: if frac > 0.5 round up, if frac < 0.5 round down,
        # if frac == 0.5 round to even
        result = tl.where(frac > 0.5, floored + 1,
                   tl.where(frac < 0.5, floored,
                   tl.where(floored % 2 == 0, floored, floored + 1)))
        rounded = result * rounding_divisor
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
        BLOCK = 4096
        grid = (256,)
        _pad_round_kernel[grid](
            x, out, batch, channels, in_h, in_w,
            pad_left, pad_top, self.rounding_divisor,
            BLOCK=BLOCK,
        )
        return out
