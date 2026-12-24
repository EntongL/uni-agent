import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_adaptive_avgpool2d_kernel(
    x_ptr, out_ptr,
    batch, channels, in_h, in_w, out_h, out_w,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # Each program handles one (batch, channel) pair
    # and computes all out_h * out_w output elements
    pid = tl.program_id(0)
    b = pid // channels
    ch = pid % channels

    for oh in range(0, out_h):
        for ow in range(0, out_w):
            in_h0 = (oh * in_h) // out_h
            in_h1 = ((oh + 1) * in_h) // out_h
            in_w0 = (ow * in_w) // out_w
            in_w1 = ((ow + 1) * in_w) // out_w

            h_offs = tl.arange(0, BLOCK_H)
            w_offs = tl.arange(0, BLOCK_W)
            h_mask = h_offs < (in_h1 - in_h0)
            w_mask = w_offs < (in_w1 - in_w0)
            mask2d = h_mask[:, None] & w_mask[None, :]

            base = ((b * channels + ch) * in_h + in_h0) * in_w + in_w0
            offsets = h_offs[:, None] * in_w + w_offs[None, :]
            region = tl.load(x_ptr + base + offsets, mask=mask2d, other=0.0)
            # Apply isneginf: convert -inf to 1.0, everything else to 0.0
            isneginf_vals = tl.where(region == float('-inf'), 1.0, 0.0)
            total = tl.sum(isneginf_vals)
            count = tl.sum(mask2d.to(tl.float32))
            avg = total / count

            out_idx = ((b * channels + ch) * out_h + oh) * out_w + ow
            tl.store(out_ptr + out_idx, avg)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        batch, channels, in_h, in_w = x.shape
        out_h, out_w = self.output_size
        out = torch.empty((batch, channels, out_h, out_w), dtype=torch.float32, device=x.device)
        grid = (batch * channels,)
        _isneginf_adaptive_avgpool2d_kernel[grid](
            x, out,
            batch, channels, in_h, in_w, out_h, out_w,
            BLOCK_H=64, BLOCK_W=64,
        )
        return out
