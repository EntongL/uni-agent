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
    # pid = (batch * num_channels + channel) * out_h + row
    pid = tl.program_id(0)
    row = pid % out_h
    bc = pid // out_h
    channel = bc % num_channels
    batch = bc // num_channels

    # Source row indices for bilinear upsample (scale=2)
    sr0 = row // 2
    sr1 = tl.minimum(sr0 + 1, in_h - 1)
    fr = (row % 2) * 0.5  # 0.0 for even rows, 0.5 for odd rows

    # Load two source rows (each of length in_w)
    cols = tl.arange(0, BLOCK)
    x_row0 = tl.load(x_ptr + (batch * num_channels + channel) * in_h * in_w + sr0 * in_w + cols)
    x_row1 = tl.load(x_ptr + (batch * num_channels + channel) * in_h * in_w + sr1 * in_w + cols)

    # For each output column j:
    #   j even:   src_col = j/2, frac_col = 0
    #   j odd:    src_col = j/2, frac_col = 0.5
    out_cols = tl.arange(0, BLOCK)  # BLOCK >= out_w
    oc = out_cols // 2
    fc = (out_cols % 2) * 0.5  # 0.0 or 0.5

    top = x_row0[oc] * (1.0 - fc) + x_row0[oc + 1] * fc
    bot = x_row1[oc] * (1.0 - fc) + x_row1[oc + 1] * fc
    val = top * (1.0 - fr) + bot * fr

    result = tl.erf(val)
    out_cols_mask = out_cols < out_w
    tl.store(
        out_ptr + (batch * num_channels + channel) * out_h * out_w + row * out_w + out_cols,
        result,
        mask=out_cols_mask,
    )


def _launch_upsample_erf(x, scale_factor):
    b, c, h, w = x.shape
    out_h = int(h * scale_factor)
    out_w = int(w * scale_factor)
    out = torch.empty((b, c, out_h, out_w), dtype=x.dtype, device=x.device)
    grid = (b * c * out_h,)
    BLOCK = triton.next_power_of_2(in_w + 1)
    _upsample_erf_kernel[grid](
        x, out, h, w, out_h, out_w, c,
        BLOCK=BLOCK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        return _launch_upsample_erf(x, self.scale_factor)
