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
    BW: tl.constexpr,
):
    b = tl.program_id(0)
    out_h = height - kh + 1
    out_w = width - kw + 1
    total_sp = out_h * out_w

    for sp_start in range(0, total_sp, BW):
        sp_offsets = sp_start + tl.arange(0, BW)
        sp_mask = sp_offsets < total_sp
        oh = sp_offsets // out_w
        ow = sp_offsets % out_w

        for c in range(C):
            for ky in range(kh):
                for kx in range(kw):
                    # After roll by shift: rolled[i,j] = x[(i-shift)%H, (j-shift)%W]
                    # unfold at (oh,ow) with kernel (ky,kx) reads rolled[oh+ky, ow+kx]
                    # = x[(oh+ky-shift)%H, (ow+kx-shift)%W]
                    # Handle negative modulo explicitly
                    ih_raw = oh + ky - shift
                    iw_raw = ow + kx - shift
                    ih = tl.where(ih_raw < 0, ih_raw + height, ih_raw)
                    iw = tl.where(iw_raw < 0, iw_raw + width, iw_raw)
                    vals = tl.load(x_ptr + b * C * height * width
                                   + c * height * width
                                   + ih * width + iw,
                                   mask=sp_mask, other=0.0)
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
            BW=BW,
        )
        return out
