import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose1d_kernel(
    x_ptr, wt_ptr, tb_ptr, out_ptr,
    in_channels, out_channels, width, out_width,
    kernel_size, stride, padding,
    BLOCK_W: tl.constexpr,
):
    # ConvTranspose1d: out[b, oc, o] = tb[oc] + sum_k sum_ic x[b, ic, o + k - padding] * Wt[oc, ic, k]
    # valid when 0 <= o + k - padding < width
    b = tl.program_id(0)
    oc = tl.program_id(1)

    o = tl.arange(0, BLOCK_W)
    o_mask = o < out_width

    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for k in range(kernel_size):
        p = o + k - padding
        p_mask = (p >= 0) & (p < width) & o_mask
        for ic in range(in_channels):
            x_vals = tl.load(
                x_ptr + b * in_channels * width + ic * width + p,
                mask=p_mask, other=0.0,
            ).to(tl.float32)
            w_val = tl.load(
                wt_ptr + oc * in_channels * kernel_size + ic * kernel_size + k
            )
            acc += x_vals * w_val

    tb = tl.load(tb_ptr + oc).to(tl.float32)
    acc += tb

    tl.store(
        out_ptr + b * out_channels * out_width + oc * out_width + o,
        acc.to(out_ptr.dtype.element_ty),
        mask=o_mask,
    )


@triton.jit
def _conv1d_bias_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, module_bias_ptr, out_ptr,
    in_channels, out_channels, width, kernel_size, out_width,
    oc_start, oc_end,
    BLOCK_W: tl.constexpr,
):
    # out[b, oc, o] = conv_bias[oc] + module_bias[oc]
    #               + sum_k sum_ic x[b, ic, o + k] * W[oc, ic, k]
    # grid: (B, num_oc_groups); each program handles oc in [oc_start, oc_end)
    b = tl.program_id(0)
    g = tl.program_id(1)

    o = tl.arange(0, BLOCK_W)
    o_mask = o < out_width

    for oc in range(oc_start, oc_end):
        acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        for k in range(kernel_size):
            p = o + k
            p_mask = (p >= 0) & (p < width) & o_mask
            for ic in range(in_channels):
                x_vals = tl.load(
                    x_ptr + b * in_channels * width + ic * width + p,
                    mask=p_mask, other=0.0,
                ).to(tl.float32)
                w_val = tl.load(
                    weight_ptr + oc * in_channels * kernel_size
                    + ic * kernel_size + k
                )
                acc += x_vals * w_val

        cb = tl.load(conv_bias_ptr + oc).to(tl.float32)
        mb = tl.load(module_bias_ptr + oc).to(tl.float32)
        acc += cb + mb

        tl.store(
            out_ptr + b * out_channels * out_width + oc * out_width + o,
            acc.to(out_ptr.dtype.element_ty),
            mask=o_mask,
        )


class ModelNew(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels_transpose,
        out_channels_conv,
        kernel_size_transpose,
        kernel_size_conv,
        stride,
        padding,
        bias_shape,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels_transpose = out_channels_transpose
        self.out_channels_conv = out_channels_conv
        self.kernel_size_transpose = kernel_size_transpose
        self.kernel_size_conv = kernel_size_conv
        self.stride = stride
        self.padding = padding
        self.conv_transpose = nn.ConvTranspose1d(
            in_channels, out_channels_transpose, kernel_size_transpose,
            stride=stride, padding=padding,
        )
        self.conv = nn.Conv1d(
            out_channels_transpose, out_channels_conv, kernel_size_conv,
            padding=padding,
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C_in, W = x.shape
        Kt = self.kernel_size_transpose
        Kc = self.kernel_size_conv
        stride = self.stride
        padding = self.padding
        C_mid = self.out_channels_transpose
        C_out = self.out_channels_conv

        out_width_t = (W - 1) * stride + Kt - 2 * padding
        out_width_c = out_width_t + 2 * padding - Kc + 1

        mid = torch.empty(
            (B, C_mid, out_width_t), device=x.device, dtype=x.dtype
        )
        out = torch.empty(
            (B, C_out, out_width_c), device=x.device, dtype=x.dtype
        )

        BLOCK_W = 256
        # conv_transpose grid (B, C_mid) = 64 * 256 = 16384 (< 65536).
        _conv_transpose1d_kernel[(B, C_mid)](
            x, self.conv_transpose.weight, self.conv_transpose.bias, mid,
            C_in, C_mid, W, out_width_t, Kt, stride, padding,
            BLOCK_W=BLOCK_W,
        )
        # conv1d: B * C_out = 65536 would exceed the 65535 coreDim limit, so
        # split the 1024 output channels into 2 groups of 512 (grid 64*512).
        num_groups = 2
        per_group = C_out // num_groups
        _conv1d_bias_kernel[(B, num_groups)](
            mid, self.conv.weight, self.conv.bias, self.bias, out,
            C_mid, C_out, out_width_t, Kc, out_width_c,
            0, per_group,
            BLOCK_W=BLOCK_W,
        )
        _conv1d_bias_kernel[(B, num_groups)](
            mid, self.conv.weight, self.conv.bias, self.bias, out,
            C_mid, C_out, out_width_t, Kc, out_width_c,
            per_group, C_out,
            BLOCK_W=BLOCK_W,
        )
        return out
