import torch
import triton
import triton.language as tl


@triton.jit
def _erf_conv1d_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, extra_bias_ptr, out_ptr,
    batch_size, in_channels, out_channels, width,
    BLOCK_W: tl.constexpr,
):
    # Each program handles one (batch, out_channel) pair and tiles over width
    b = tl.program_id(0)
    oc = tl.program_id(1)

    cb_val = tl.load(conv_bias_ptr + oc)
    eb_val = tl.load(extra_bias_ptr + oc)
    total_bias = cb_val + eb_val

    for w0 in range(0, width, BLOCK_W):
        w_idx = w0 + tl.arange(0, BLOCK_W)
        w_mask = w_idx < width

        acc = tl.zeros([BLOCK_W], dtype=tl.float32)
        for ic in range(in_channels):
            x0 = tl.load(x_ptr + b * in_channels * width + ic * width + w_idx - 1,
                         mask=w_mask & (w_idx - 1 >= 0), other=0.0)
            x1 = tl.load(x_ptr + b * in_channels * width + ic * width + w_idx,
                         mask=w_mask, other=0.0)
            x2 = tl.load(x_ptr + b * in_channels * width + ic * width + w_idx + 1,
                         mask=w_mask & (w_idx + 1 < width), other=0.0)

            x0_e = tl.erf(x0)
            x1_e = tl.erf(x1)
            x2_e = tl.erf(x2)

            w0_val = tl.load(weight_ptr + oc * in_channels * 3 + ic * 3 + 0)
            w1_val = tl.load(weight_ptr + oc * in_channels * 3 + ic * 3 + 1)
            w2_val = tl.load(weight_ptr + oc * in_channels * 3 + ic * 3 + 2)

            acc += x0_e * w0_val + x1_e * w1_val + x2_e * w2_val

        result = acc + total_bias
        tl.store(out_ptr + b * out_channels * width + oc * width + w_idx, result, mask=w_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv1d = torch.nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = torch.nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size, in_channels, width = x.shape
        out_channels = self.conv1d.out_channels
        out = torch.empty(batch_size, out_channels, width, device=x.device, dtype=x.dtype)
        BLOCK_W = 128
        grid = (batch_size, out_channels)
        _erf_conv1d_kernel[grid](x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
                                 batch_size, in_channels, out_channels, width,
                                 BLOCK_W=BLOCK_W)
        return out
