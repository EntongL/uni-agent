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
    BLOCK_D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, out_channel)
    oc = pid % out_channels
    b = pid // out_channels

    d_offsets = tl.arange(0, BLOCK_D)
    h_offsets = tl.arange(0, BLOCK_H)
    w_offsets = tl.arange(0, BLOCK_W)

    acc = tl.zeros([BLOCK_D, BLOCK_H, BLOCK_W], dtype=tl.float32)

    for ic in range(in_channels):
        for kd_i in range(kd):
            for kh_i in range(kh):
                for kw_i in range(kw):
                    # output position o maps to input position:
                    # o = i*stride - padding + k  =>  i = (o + padding - k) / stride
                    # valid when (o + padding - k) % stride == 0 and 0 <= i < in_size
                    num_d = d_offsets + pd - kd_i
                    num_h = h_offsets + ph - kh_i
                    num_w = w_offsets + pw - kw_i
                    valid_d = (num_d % sd == 0) & (num_d >= 0)
                    valid_h = (num_h % sh == 0) & (num_h >= 0)
                    valid_w = (num_w % sw == 0) & (num_w >= 0)
                    i_d = num_d // sd
                    i_h = num_h // sh
                    i_w = num_w // sw
                    i_valid = (valid_d & (i_d < in_depth))[:, None, None] & \
                              (valid_h & (i_h < in_height))[None, :, None] & \
                              (valid_w & (i_w < in_width))[None, None, :]
                    x_val = tl.load(
                        x_ptr + (b * in_channels + ic) * in_depth * in_height * in_width
                        + i_d[:, None, None] * in_height * in_width
                        + i_h[None, :, None] * in_width
                        + i_w[None, None, :],
                        mask=i_valid, other=0.0,
                    )
                    w_val = tl.load(weight_ptr + (ic * out_channels + oc) * kd * kh * kw
                                    + kd_i * kh * kw + kh_i * kw + kw_i)
                    acc += x_val * w_val

    bias_val = tl.load(bias_ptr + oc)
    result = tl.abs(acc + bias_val)
    out_mask = (d_offsets < out_depth)[:, None, None] & \
               (h_offsets < out_height)[None, :, None] & \
               (w_offsets < out_width)[None, None, :]
    tl.store(
        out_ptr + (b * out_channels + oc) * out_depth * out_height * out_width
        + d_offsets[:, None, None] * out_height * out_width
        + h_offsets[None, :, None] * out_width
        + w_offsets[None, None, :],
        result, mask=out_mask,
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
        self.weight = nn.Parameter(torch.randn(in_channels, out_channels, *kernel_size))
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
        BLOCK_D = 32
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (batch_size * self.out_channels,)
        _conv_transpose3d_kernel[grid](
            x, self.weight, self.bias, out,
            batch_size, in_channels, self.out_channels,
            in_depth, in_height, in_width,
            kd, kh, kw,
            sd, sh, sw,
            pd, ph, pw,
            out_depth, out_height, out_width,
            BLOCK_D=BLOCK_D, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
