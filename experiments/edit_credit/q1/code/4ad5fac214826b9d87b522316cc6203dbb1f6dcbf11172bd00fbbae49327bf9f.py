import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(x_ptr, out_ptr, batch_size, in_channels, height, width,
                       k_h, k_w, d_h, d_w, pad_h, pad_w, s_h, s_w,
                       BLOCK_C: tl.constexpr, BLOCK_O: tl.constexpr):
    o = tl.program_id(0)
    c = tl.program_id(1)
    n = tl.program_id(2)

    # out shape: (batch, in_channels*k_h*k_w, out_h, out_w)
    # channel index in out = c_in * k_h * k_w + (i_h * k_w + i_w)
    # value = x[n, c_in, pad_h + o*s_h + i_h*d_h, pad_w + o*s_w + i_w*d_w]
    # We compute min over the (k_h*k_w) spatial taps for each (n, c_in, o)

    # out_h and out_w
    eff_h = (height - 1) * d_h + 1 + 2 * pad_h
    eff_w = (width - 1) * d_w + 1 + 2 * pad_w
    out_h = (eff_h - k_h) // s_h + 1
    out_w = (eff_w - k_w) // s_w + 1

    # o is linear index into (out_h, out_w)
    oh = o // out_w
    ow = o % out_w

    # base coordinates in the padded input
    base_h = pad_h + oh * s_h
    base_w = pad_w + ow * s_w

    # iterate over channels in blocks of BLOCK_C
    # for each channel, compute min over all k_h*k_w taps
    result = tl.full([BLOCK_C], float('inf'), dtype=tl.float32)

    for c_start in range(0, in_channels, BLOCK_C):
        c_idx = c_start + tl.arange(0, BLOCK_C)
        c_mask = c_idx < in_channels

        # for each tap (i_h, i_w), load x[n, c_idx, base_h + i_h*d_h, base_w + i_w*d_w]
        # and take min over taps
        ch_min = tl.full([BLOCK_C], float('inf'), dtype=tl.float32)
        for i_h in tl.range(0, k_h):
            for i_w in tl.range(0, k_w):
                h_coord = base_h + i_h * d_h
                w_coord = base_w + i_w * d_w
                # bounds check: 0 <= h_coord < height, 0 <= w_coord < width
                h_valid = (h_coord >= 0) & (h_coord < height)
                w_valid = (w_coord >= 0) & (w_coord < width)
                if h_valid and w_valid:
                    vals = tl.load(x_ptr + n * in_channels * height * width
                                    + c_idx * height * width
                                    + h_coord * width + w_coord,
                                   mask=c_mask, other=float('inf'))
                    ch_min = tl.minimum(ch_min, vals)
        result = tl.minimum(result, ch_min)

    # store: out[n, c_idx * k_h * k_w + tap_idx, oh, ow]
    # but we need min over taps, so out[n, c_in * k_h*k_w + ?, oh, ow]
    # Actually the output of unfold is (N, C*kH*kW, H_out, W_out)
    # then min over dim=1 gives (N, H_out, W_out)
    # So out[n, oh, ow] = min over all c_in and taps
    # Wait, let me re-read: x = self.unfold(x) gives (N, C*kH*kW, H_out, W_out)
    # torch.min(x, dim=1)[0] gives (N, H_out, W_out)
    # So we just need the global min over all channels and taps

    out_val = tl.min(result, axis=0)
    tl.store(out_ptr + n * out_h * out_w + o, out_val)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.k_h, self.k_w = kernel_size
        self.d_h, self.d_w = dilation
        self.pad_h, self.pad_w = padding
        self.s_h, self.s_w = stride

    def forward(self, x):
        n, c, h, w = x.shape
        eff_h = (h - 1) * self.d_h + 1 + 2 * self.pad_h
        eff_w = (w - 1) * self.d_w + 1 + 2 * self.pad_w
        out_h = (eff_h - self.k_h) // self.s_h + 1
        out_w = (eff_w - self.k_w) // self.s_w + 1

        out = torch.empty((n, out_h, out_w), device=x.device, dtype=torch.float32)

        grid = (out_h * out_w, 1, n)
        _unfold_min_kernel[grid](
            x, out, n, c, h, w,
            self.k_h, self.k_w, self.d_h, self.d_w,
            self.pad_h, self.pad_w, self.s_h, self.s_w,
            BLOCK_C=4, BLOCK_O=1,
        )
        return out
