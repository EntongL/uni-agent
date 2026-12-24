import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    N, IC, OC, H, W, OH, OW,
    stride, padding,
    KH: tl.constexpr, KW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Each program handles one (n, oc) output slice, looping over output pixels.
    n = tl.program_id(0)
    oc = tl.program_id(1)

    # Loop over output height
    for oh0 in range(0, OH, BLOCK):
        oh = (oh0 + tl.arange(0, BLOCK))[:, None]
        oh_mask = oh < OH
        for ow0 in range(0, OW, BLOCK):
            ow = (ow0 + tl.arange(0, BLOCK))[None, :]
            ow_mask = ow < OW
            acc = tl.zeros((BLOCK, BLOCK), dtype=x_ptr.dtype.element_ty)
            for ic in range(IC):
                for kh in range(KH):
                    for kw in range(KW):
                        # transposed conv: input coord ih = (oh + padding - kh) / stride
                        num_h = oh + padding - kh
                        num_w = ow + padding - kw
                        div_h = num_h // stride
                        div_w = num_w // stride
                        ih = div_h
                        iw = div_w
                        valid_h = (num_h % stride == 0) & (num_h >= 0)
                        valid_w = (num_w % stride == 0) & (num_w >= 0)
                        mask = valid_h & valid_w & (ih < H) & (iw < W) & oh_mask & ow_mask
                        x_val = tl.load(
                            x_ptr + n * IC * H * W
                            + ic * H * W
                            + ih * W + iw,
                            mask=mask,
                            other=0.0,
                        )
                        # weight layout (IC, OC, KH, KW)
                        w_val = tl.load(
                            w_ptr + ic * OC * KH * KW
                            + oc * KH * KW
                            + kh * KW + kw
                        )
                        acc += x_val * w_val
            # add bias
            b_val = tl.load(bias_ptr + oc)
            acc += b_val
            tl.store(
                out_ptr + n * OC * OH * OW
                + oc * OH * OW
                + oh * OW + ow,
                acc,
                mask=oh_mask & ow_mask,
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
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = torch.floor(x)
        N, IC, H, W = x.shape
        OC = self.out_channels
        stride = self.stride
        padding = self.padding
        output_padding = self.output_padding
        KH = self.kernel_size
        KW = self.kernel_size
        OH = (H - 1) * stride - 2 * padding + output_padding + KH
        OW = (W - 1) * stride - 2 * padding + output_padding + KW
        out = torch.empty((N, OC, OH, OW), device=x.device, dtype=x.dtype)
        weight = self.conv_transpose.weight
        bias = self.bias.reshape(OC)
        BLOCK = 16
        grid = (N, OC)
        _conv_transpose_kernel[grid](
            x, weight, bias, out,
            N, IC, OC, H, W, OH, OW,
            stride, padding,
            KH=KH, KW=KW,
            BLOCK=BLOCK,
        )
        return out
