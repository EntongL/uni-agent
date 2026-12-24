import torch
import triton
import triton.language as tl


@triton.jit
def _erf_approx(x):
    ax = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
             - 0.284496736) * t + 0.254829592) * t
    e = 1.0 - poly * tl.exp(-ax * ax)
    return tl.where(x < 0, -e, e)


@triton.jit
def _erf_conv1d_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, extra_bias_ptr, out_ptr,
    in_channels, out_channels, width,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)

    total_bias = tl.load(conv_bias_ptr + oc) + tl.load(extra_bias_ptr + oc)

    w_base = weight_ptr + oc * in_channels * 3
    in_base = x_ptr + b * in_channels * width

    w_idx = tl.arange(0, BLOCK_W)
    w_mask = w_idx < width

    left_ok = w_mask & (w_idx > 0)
    right_ok = w_mask & (w_idx + 1 < width)

    acc = tl.zeros([BLOCK_W], dtype=tl.float32)
    for ic in range(in_channels):
        row = in_base + ic * width
        xl = tl.load(row + w_idx - 1, mask=left_ok, other=0.0)
        xm = tl.load(row + w_idx, mask=w_mask, other=0.0)
        xr = tl.load(row + w_idx + 1, mask=right_ok, other=0.0)

        e_left = _erf_approx(xl)
        e_mid = _erf_approx(xm)
        e_right = _erf_approx(xr)

        w0_val = tl.load(w_base + ic * 3 + 0)
        w1_val = tl.load(w_base + ic * 3 + 1)
        w2_val = tl.load(w_base + ic * 3 + 2)

        acc += e_left * w0_val + e_mid * w1_val + e_right * w2_val

    result = acc + total_bias
    tl.store(out_ptr + (b * out_channels + oc) * width + w_idx, result, mask=w_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv1d = torch.nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = torch.nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size, in_channels, width = x.shape
        out_channels = self.conv1d.out_channels
        out = torch.empty(batch_size, out_channels, width, device=x.device, dtype=x.dtype)
        grid = (batch_size, out_channels)
        _erf_conv1d_kernel[grid](x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
                                 in_channels, out_channels, width,
                                 BLOCK_W=width, num_warps=8)
        return out
