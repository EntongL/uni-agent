import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose1d_pad_bias_kernel(
    x_ptr, wt_ptr, tb_ptr, bias_ptr, out_ptr,
    in_channels, out_channels, width, out_width, last_dim,
    kernel_size, stride, padding,
    BLOCK_OC: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # Reference:
    #   y = ConvTranspose1d(x)            -> (N, C, out_width)
    #   y = F.pad(y, (1, 2, 0, 0))        -> pads last dim by 1+2=3 -> (N, C, out_width+3)
    #   y = y + bias                      -> bias (C,1) broadcasts over last dim
    # ConvTranspose1d:
    #   conv[b, oc, o] = tb[oc] + sum_k sum_ic x[b, ic, o - k] * Wt[oc, ic, k]
    #   valid when 0 <= o - k < width
    # Final: out[b, oc, o] = conv[b, oc, o] + bias[oc] for o < out_width,
    #        out[b, oc, o] = 0 for out_width <= o < out_width+3 (padded region).
    b = tl.program_id(0)
    oc0 = tl.program_id(1) * BLOCK_OC

    o = tl.arange(0, BLOCK_W)
    o_mask = o < out_width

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

    # out layout: (N, C, last_dim); index = (b*C + oc)*last_dim + o
    # Build the index as a sum of separately-broadcast terms so each product
    # has a single non-scalar dimension (avoids incompatible-shape broadcast).
    oc_idx = (b * out_channels + (oc0 + oc)) * last_dim  # (BLOCK_OC,)
    o_idx = o                                            # (BLOCK_W,)
    tl.store(
        out_ptr + oc_idx[:, None] + o_idx[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=oc_mask[:, None] & o_mask[None, :],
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
        # F.pad(x, (1, 2, 0, 0)) on the 3-D conv output pads the last dim by 1+2=3.
        last_dim = out_width + 3

        out = torch.zeros(
            (x.shape[0], self.out_channels, last_dim),
            device=x.device, dtype=x.dtype,
        )

        BLOCK_OC = 16
        BLOCK_W = 64
        grid = (x.shape[0], triton.cdiv(self.out_channels, BLOCK_OC))
        _conv_transpose1d_pad_bias_kernel[grid](
            x, wt, tb, self.bias, out,
            self.in_channels, self.out_channels, width, out_width, last_dim,
            self.kernel_size, self.stride, self.padding,
            BLOCK_OC=BLOCK_OC, BLOCK_W=BLOCK_W,
        )
        return out
