import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose1d_pad_bias_kernel(
    x_ptr, wt_ptr, tb_ptr, bias_ptr, out_ptr,
    in_channels, out_channels, width, out_width,
    kernel_size, stride, padding,
    BLOCK_OC: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # ConvTranspose1d:
    #   out[b, oc, o] = tb[oc] + sum_k sum_ic x[b, ic, o - k] * Wt[oc, ic, k]
    #   valid when 0 <= o - k < width
    # Then F.pad(x, (1, 2, 0, 0)): pad 1 on left, 2 on right of the width dim.
    #   padded[b, oc, p] = out[b, oc, p - 1]  for 1 <= p - 1 < out_width
    # Then add bias[oc] (shape (out_channels, 1), broadcast over width).
    # Final result width = out_width + 3.
    b = tl.program_id(0)
    oc0 = tl.program_id(1) * BLOCK_OC

    # p indexes the final (padded) width dimension
    p = tl.arange(0, BLOCK_W)
    final_width = out_width + 3
    p_mask = p < final_width
    src = p - 1
    src_mask = (src >= 0) & (src < out_width)

    oc = tl.arange(0, BLOCK_OC)
    oc_mask = oc < out_channels

    acc = tl.zeros((BLOCK_OC, BLOCK_W), dtype=tl.float32)
    for k in range(kernel_size):
        # source position in conv output for padded index p is src = p - 1
        # conv input index = src - k
        q = src - k
        q_mask = (q >= 0) & (q < width) & src_mask
        for ic in range(in_channels):
            x_vals = tl.load(
                x_ptr + b * in_channels * width + ic * width + q,
                mask=q_mask, other=0.0,
            ).to(tl.float32)
            w_vals = tl.load(
                wt_ptr + (oc0 + oc) * in_channels * kernel_size
                + ic * kernel_size + k,
                mask=oc_mask, other=0.0,
            )
            acc += w_vals[:, None] * x_vals[None, :]

    tb = tl.load(tb_ptr + oc0 + oc, mask=oc_mask, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + oc0 + oc, mask=oc_mask, other=0.0).to(tl.float32)
    acc += (tb + bias)[:, None]

    # zero out positions that fall outside the conv output (padding regions)
    acc = tl.where(src_mask[None, :], acc, 0.0)

    tl.store(
        out_ptr + b * out_channels * final_width
        + (oc0 + oc)[:, None] * final_width + p[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=oc_mask[:, None] & p_mask[None, :],
    )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.conv_transpose = nn.ConvTranspose1d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        wt = self.conv_transpose.weight
        tb = self.conv_transpose.bias
        if tb is None:
            tb = torch.zeros(self.out_channels, device=x.device, dtype=x.dtype)

        width = x.shape[-1]
        out_width = (width - 1) * self.stride - 2 * self.padding + self.output_padding + self.kernel_size
        final_width = out_width + 3

        out = torch.empty(
            (x.shape[0], self.out_channels, final_width),
            device=x.device, dtype=x.dtype,
        )

        BLOCK_OC = 16
        BLOCK_W = 64
        grid = (x.shape[0], triton.cdiv(self.out_channels, BLOCK_OC))
        _conv_transpose1d_pad_bias_kernel[grid](
            x, wt, tb, self.bias, out,
            self.in_channels, self.out_channels, width, out_width,
            self.kernel_size, self.stride, self.padding,
            BLOCK_OC=BLOCK_OC, BLOCK_W=BLOCK_W,
        )
        return out
