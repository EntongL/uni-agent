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
    #   conv[b, oc, o] = tb[oc] + sum_k sum_ic x[b, ic, o - k] * Wt[oc, ic, k]
    #   valid when 0 <= o - k < width
    # F.pad(x, (1, 2, 0, 0)) on 4D (N, C, L, 1) pads the LAST dim (size 1):
    #   1 on left, 2 on right  ->  last dim becomes 3.
    #   result[b, oc, o, j] = conv[b, oc, o] + bias[oc]   for j in {0,1,2}
    # Final shape: (N, C, out_width, 3).
    b = tl.program_id(0)
    oc0 = tl.program_id(1) * BLOCK_OC

    o = tl.arange(0, BLOCK_W)
    o_mask = o < out_width
    j = tl.arange(0, 4)
    j_mask = j < 3

    oc = tl.arange(0, BLOCK_OC)
    oc_mask = oc < out_channels

    acc = tl.zeros((BLOCK_OC, BLOCK_W), dtype=tl.float32)
    for k in range(kernel_size):
        p = o - k
        p_mask = (p >= 0) & (p < width)
        for ic in range(in_channels):
            x_vals = tl.load(
                x_ptr + b * in_channels * width + ic * width + p,
                mask=p_mask, other=0.0,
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

    # out layout: (N, C, out_width, 3); index = ((b*C + oc)*out_width + o)*3 + j
    # Build the index as a sum of separately-broadcast terms so each product
    # has a single non-scalar dimension (avoids incompatible-shape broadcast).
    oc_idx = (b * out_channels + (oc0 + oc)) * out_width * 3  # (BLOCK_OC,)
    o_idx = o * 3                                              # (BLOCK_W,)
    j_idx = j                                                  # (BLOCK_J,)
    tl.store(
        out_ptr + oc_idx[:, None, None] + o_idx[None, :, None] + j_idx[None, None, :],
        acc[:, :, None].to(out_ptr.dtype.element_ty),
        mask=oc_mask[:, None, None] & o_mask[None, :, None] & j_mask[None, None, :],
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
        # ConvTranspose1d output length: (width - kernel_size)*stride + 2*padding - output_padding + 1
        out_width = (width - self.kernel_size) * self.stride + 2 * self.padding - self.output_padding + 1

        out = torch.empty(
            (x.shape[0], self.out_channels, out_width, 3),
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
