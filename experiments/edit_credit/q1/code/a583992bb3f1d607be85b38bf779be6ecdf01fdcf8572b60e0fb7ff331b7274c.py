import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    x_ptr, out_ptr,
    height, width,
    shift,
    kh, kw,
    C,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    n_b = tl.num_programs(0)
    b = tl.program_id(0)
    # Each program handles a tile of output rows for this batch.
    # Output shape: [B, C*kh*kw, (H-kh+1)*(W-kw+1)]
    out_h = height - kh + 1
    out_w = width - kw + 1
    # total output columns per (b, channel-filter) = out_h * out_w
    # We iterate over output rows (out_h) and columns (out_w).
    # For each output position (oh, ow), we need kh*kw input values.
    # Input value at (c, ih, iw) where ih = (oh + shift) % height, iw = (ow + shift) % width
    # unfold output layout: out[b, c*kh*kw + kh*kw_i, ow*? ]
    # Actually F.unfold output: [B, C*kh*kw, L] where L = out_h*out_w
    # Index: for channel c, kernel position (ky, kx), spatial position (oh, ow):
    #   out[b, c*kh*kw + ky*kw + kx, oh*out_w + ow] = x[b, c, (oh+ky+shift)%height, (ow+kx+shift)%width]

    # Tile over output spatial positions
    # Total spatial positions = out_h * out_w
    total_sp = out_h * out_w
    # Process tiles of BW spatial positions
    for sp_start in range(0, total_sp, BW):
        sp_offsets = sp_start + tl.arange(0, BW)
        sp_mask = sp_offsets < total_sp
        oh = sp_offsets // out_w
        ow = sp_offsets % out_w

        # For each kernel position (ky, kx) and channel c
        # We'll loop over channels and kernel positions
        for c in range(C):
            for ky in range(kh):
                for kx in range(kw):
                    ih = (oh + ky + shift) % height
                    iw = (ow + kx + shift) % width
                    # Load input values: x[b, c, ih, iw]
                    vals = tl.load(x_ptr + b * C * height * width
                                   + c * height * width
                                   + ih * width + iw,
                                   mask=sp_mask, other=0.0)
                    # Store to output
                    out_idx = b * (C * kh * kw) * total_sp \
                        + (c * kh * kw + ky * kw + kx) * total_sp \
                        + sp_offsets
                    tl.store(out_ptr + out_idx, vals, mask=sp_mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.height = height
        self.width = width

    def forward(self, x):
        B, C, H, W = x.shape
        kh, kw = self.kernel_size
        shift = self.shift_amount
        out_h = H - kh + 1
        out_w = W - kw + 1
        total_sp = out_h * out_w
        out = torch.empty((B, C * kh * kw, total_sp), device=x.device, dtype=x.dtype)
        BW = 256
        grid = (B,)
        _roll_unfold_kernel[grid](
            x, out,
            H, W,
            shift,
            kh, kw,
            C,
            BH=64,
            BW=BW,
        )
        return out
