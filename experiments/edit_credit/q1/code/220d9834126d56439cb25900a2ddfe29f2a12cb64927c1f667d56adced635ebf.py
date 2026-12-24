import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_upsample_kernel(
    x_ptr, out_ptr,
    batch_size, in_channels, height, width,
    kernel_h, kernel_w, stride_h, stride_w,
    pad_h, pad_w,
    out_h, out_w,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, output_row) pair.
    # Output layout: [batch, out_h, out_w, in_channels]
    # out_h = (height - kernel_h) // stride_h + 1
    # out_w = (width - kernel_w) // stride_w + 1
    # For each output position (oh, ow), the patch is x[c, oh*stride_h + kh, ow*stride_w + kw]
    # for kh in [0, kernel_h), kw in [0, kernel_w), c in [0, in_channels)
    #
    # Unfold output: [batch, in_channels * kernel_h * kernel_w, height * width]
    # where the column index = oh * out_w + ow
    #
    # After upsample (scale_factor=2) on the last dim:
    # output: [batch, in_channels * kernel_h * kernel_w, 2 * height * width]
    # out[batch, channel, 2*col] = unfold[batch, channel, col]
    # out[batch, channel, 2*col+1] = unfold[batch, channel, col]

    b = tl.program_id(0)
    oh = tl.program_id(1)

    # For this output row oh, iterate over all output columns ow
    # and all channels/patch positions
    # Total output columns for this (b, oh): out_w
    # For each ow, we have in_channels * kernel_h * kernel_w values
    # Each value is duplicated twice in the upsampled output

    # We process the output for this (b, oh) row.
    # The upsampled output has 2 * out_w columns for this row.
    # out[2*ow] and out[2*ow+1] both equal the unfold value at column ow.

    # Loop over ow in blocks
    for ow_start in range(0, out_w, BLOCK):
        ow_idx = ow_start + tl.arange(0, BLOCK)
        ow_mask = ow_idx < out_w

        # For each (ow, c, kh, kw), compute the input value
        # We'll iterate over c, kh, kw in nested loops
        for c in range(0, in_channels):
            for kh in range(0, kernel_h):
                for kw in range(0, kernel_w):
                    # Input position
                    in_h = oh * stride_h + kh
                    in_w = ow_idx * stride_w + kw
                    in_w_mask = ow_mask & (in_w < width)

                    # Load from input: x[b, c, in_h, in_w]
                    vals = tl.load(
                        x_ptr + b * in_channels * height * width
                        + c * height * width
                        + in_h * width
                        + in_w,
                        mask=in_w_mask,
                        other=0.0,
                    )

                    # Output channel index: c * kernel_h * kernel_w + kh * kernel_w + kw
                    out_ch = c * kernel_h * kernel_w + kh * kernel_w + kw

                    # Output column in upsampled space: 2 * ow and 2 * ow + 1
                    # Output layout: [batch, out_ch_total, 2 * total_cols]
                    # where total_cols = out_h * out_w
                    # For row oh, column ow: linear col = oh * out_w + ow
                    # Upsampled col = 2 * (oh * out_w + ow)
                    total_cols = out_h * out_w
                    base_col = oh * out_w + ow_idx

                    out_ptr_offset = (
                        b * (in_channels * kernel_h * kernel_w) * (2 * total_cols)
                        + out_ch * (2 * total_cols)
                    )

                    tl.store(
                        out_ptr + out_ptr_offset + 2 * base_col,
                        vals,
                        mask=ow_mask,
                    )
                    tl.store(
                        out_ptr + out_ptr_offset + 2 * base_col + 1,
                        vals,
                        mask=ow_mask,
                    )


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, upsampling_factor):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kernel_h, self.kernel_w = kernel_size
        else:
            self.kernel_h = self.kernel_w = kernel_size
        if isinstance(stride, (tuple, list)):
            self.stride_h, self.stride_w = stride
        else:
            self.stride_h = self.stride_w = stride
        if isinstance(padding, (tuple, list)):
            self.pad_h, self.pad_w = padding
        else:
            self.pad_h = self.pad_w = padding
        self.upsampling_factor = upsampling_factor

    def forward(self, x):
        batch_size, in_channels, height, width = x.shape
        kh, kw = self.kernel_h, self.kernel_w
        sh, sw = self.stride_h, self.stride_w
        ph, pw = self.pad_h, self.pad_w

        out_h = (height + 2 * ph - kh) // sh + 1
        out_w = (width + 2 * pw - kw) // sw + 1

        total_cols = out_h * out_w
        out_ch_total = in_channels * kh * kw
        upsampled_cols = int(self.upsampling_factor) * total_cols

        out = torch.empty(
            (batch_size, out_ch_total, upsampled_cols),
            dtype=x.dtype,
            device=x.device,
        )

        BLOCK = 32
        grid = (batch_size, out_h)
        _unfold_upsample_kernel[grid](
            x, out,
            batch_size, in_channels, height, width,
            kh, kw, sh, sw,
            ph, pw,
            out_h, out_w,
            BLOCK=BLOCK,
        )
        return out
