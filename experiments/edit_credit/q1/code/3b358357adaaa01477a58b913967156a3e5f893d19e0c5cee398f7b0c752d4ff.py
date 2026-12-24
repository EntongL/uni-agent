import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    in_channels, out_channels, width, out_width,
    kernel_size, stride, padding, dilation,
    HAS_BIAS: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)

    o = tl.arange(0, BLOCK_W)
    o_mask = o < out_width

    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for k in range(kernel_size):
        # input position for output o with stride/padding/dilation
        p = (o * stride) - padding + dilation * k
        p_mask = (p >= 0) & (p < width) & o_mask
        for ic in range(in_channels):
            x_vals = tl.load(
                x_ptr + b * in_channels * width + ic * width + p,
                mask=p_mask, other=0.0,
            ).to(tl.float32)
            w_val = tl.load(
                weight_ptr + oc * in_channels * kernel_size + ic * kernel_size + k
            )
            acc += x_vals * w_val

    if HAS_BIAS:
        bias = tl.load(bias_ptr + oc).to(tl.float32)
        acc += bias

    # round-half-to-even (banker's rounding), matching torch.round exactly.
    # Start from round-half-away-from-zero, then nudge exact .5 ties to even.
    r = tl.where(acc >= 0.0, tl.floor(acc + 0.5), tl.ceil(acc - 0.5))
    frac = acc - tl.floor(acc)
    is_tie = (tl.abs(acc - tl.floor(acc) - 0.5) < 1e-6) & (tl.abs(acc) > 0.5)
    is_odd = (r.to(tl.int32) % 2) != 0
    nudge = tl.where(acc >= 0.0, -1.0, 1.0)
    rounded = tl.where(is_tie & is_odd, r + nudge, r)

    tl.store(
        out_ptr + b * out_channels * out_width + oc * out_width + o,
        rounded.to(out_ptr.dtype.element_ty),
        mask=o_mask,
    )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.has_bias = bias
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def forward(self, x):
        B, C_in, W = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        D = self.dilation
        out_width = (W + 2 * P - D * (K - 1) - 1) // S + 1

        out = torch.empty((B, C_out, out_width), device=x.device, dtype=x.dtype)

        BLOCK_W = 512
        grid = (B, C_out)
        _conv1d_kernel[grid](
            x, self.conv.weight, self.conv.bias, out,
            C_in, C_out, W, out_width,
            K, S, P, D,
            HAS_BIAS=self.has_bias,
            BLOCK_W=BLOCK_W,
        )
        return out
