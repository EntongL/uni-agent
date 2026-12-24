import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose3d_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch_size, in_channels, out_channels,
    in_depth, in_height, in_width,
    kd, kh, kw,
    sd, sh, sw,
    pd, ph, pw,
    out_depth, out_height, out_width,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    oc = pid % out_channels
    b = pid // out_channels

    out_hw = out_height * out_width
    out_total = out_depth * out_hw
    bias_val = tl.load(bias_ptr + oc)

    for o_start in range(0, out_total, BLOCK):
        o = o_start + tl.arange(0, BLOCK)
        o_mask = o < out_total
        od = o // out_hw
        rem = o % out_hw
        oh = rem // out_width
        ow = rem % out_width

        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for ic in range(in_channels):
            for kd_i in range(kd):
                for kh_i in range(kh):
                    for kw_i in range(kw):
                        w_val = tl.load(weight_ptr + (ic * out_channels + oc) * kd * kh * kw
                                        + kd_i * kh * kw + kh_i * kw + kw_i)
                        num_d = od + pd - kd_i
                        num_h = oh + ph - kh_i
                        num_w = ow + pw - kw_i
                        valid = ((num_d % sd == 0) & (num_d >= 0)) & \
                                ((num_h % sh == 0) & (num_h >= 0)) & \
                                ((num_w % sw == 0) & (num_w >= 0))
                        i_d = num_d // sd
                        i_h = num_h // sh
                        i_w = num_w // sw
                        i_valid = valid & (i_d < in_depth) & (i_h < in_height) & (i_w < in_width) & o_mask
                        x_val = tl.load(
                            x_ptr + (b * in_channels + ic) * in_depth * in_height * in_width
                            + i_d * in_height * in_width + i_h * in_width + i_w,
                            mask=i_valid, other=0.0,
                        )
                        acc += x_val * w_val

        result = tl.abs(acc + bias_val)
        tl.store(
            out_ptr + ((b * out_channels + oc) * out_depth + od) * out_hw
            + oh * out_width + ow,
            result, mask=o_mask,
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
        self.conv_transpose3d = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size, in_channels, in_depth, in_height, in_width = x.shape
        kd, kh, kw = self.kernel_size
        sd, sh, sw = self.stride
        pd, ph, pw = self.padding
        od, oh, ow = self.output_padding
        out_depth = (in_depth - 1) * sd + kd - 2 * pd + od
        out_height = (in_height - 1) * sh + kh - 2 * ph + oh
        out_width = (in_width - 1) * sw + kw - 2 * pw + ow
        out = torch.empty((batch_size, self.out_channels, out_depth, out_height, out_width),
                          device=x.device, dtype=torch.float32)
        BLOCK = 64
        grid = (batch_size * self.out_channels,)
        _conv_transpose3d_kernel[grid](
            x, self.conv_transpose3d.weight, self.bias, out,
            batch_size, in_channels, self.out_channels,
            in_depth, in_height, in_width,
            kd, kh, kw,
            sd, sh, sw,
            pd, ph, pw,
            out_depth, out_height, out_width,
            BLOCK=BLOCK,
        )
        return out
