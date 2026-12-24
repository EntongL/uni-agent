import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_erf_kernel(
    x_ptr, out_ptr,
    in_h, in_w, out_h, out_w,
    num_channels,
    BLOCK: tl.constexpr,
):
    # Each program handles a contiguous chunk of the flattened output.
    total_out = out_h * out_w * num_channels

    for start in range(0, total_out, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total_out

        # Decompose: idx -> (batch, channel, row, col)
        col = idx % out_w
        tmp = idx // out_w
        row = tmp % out_h
        batch_ch = tmp // out_h
        channel = batch_ch % num_channels
        batch = batch_ch // num_channels

        # Bilinear upsample scale=2
        sr0 = row // 2
        sr1 = tl.minimum(sr0 + 1, in_h - 1)
        fr = (row % 2) * 0.5

        sc0 = col // 2
        sc1 = tl.minimum(sc0 + 1, in_w - 1)
        fc = (col % 2) * 0.5

        base = (batch * num_channels + channel) * in_h * in_w

        a = tl.load(x_ptr + base + sr0 * in_w + sc0, mask=mask, other=0.0)
        b = tl.load(x_ptr + base + sr0 * in_w + sc1, mask=mask, other=0.0)
        c = tl.load(x_ptr + base + sr1 * in_w + sc0, mask=mask, other=0.0)
        d = tl.load(x_ptr + base + sr1 * in_w + sc1, mask=mask, other=0.0)

        # Bilinear interpolation
        val = 0.25 * (a + b + c + d) * (1.0 - fr) * (1.0 - fc) \
            + 0.5 * (a + b) * (1.0 - fr) * fc \
            + 0.5 * (c + d) * fr * (1.0 - fc) \
            + (a + b + c + d) * fr * fc

        # Simpler: standard bilinear
        val = (a * (1.0 - fr) + c * fr) * (1.0 - fc) \
            + (b * (1.0 - fr) + d * fr) * fc

        result = tl.erf(val)
        tl.store(out_ptr + idx, result, mask=mask)


def _launch_upsample_erf(x, scale_factor):
    b, c, h, w = x.shape
    out_h = int(h * scale_factor)
    out_w = int(w * scale_factor)
    out = torch.empty((b, c, out_h, out_w), dtype=x.dtype, device=x.device)
    total_out = out_h * out_w * c
    BLOCK = 4096
    grid = (triton.cdiv(total_out, BLOCK),)
    _upsample_erf_kernel[grid](
        x, out, h, w, out_h, out_w, c,
        BLOCK=BLOCK,
        num_warps=8,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        return _launch_upsample_erf(x, self.scale_factor)
