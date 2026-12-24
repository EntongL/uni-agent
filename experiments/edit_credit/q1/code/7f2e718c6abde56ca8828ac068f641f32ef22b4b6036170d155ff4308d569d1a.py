import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_maximum_kernel(x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
                           batch_size, in_channels, out_channels, width,
                           kernel_size, BL):
    b = tl.program_id(0)
    oc = tl.program_id(1)

    # weight layout: (out_channels, in_channels, kernel_size)
    # conv_bias layout: (out_channels,)
    # bias layout: (out_channels, 1)

    l = tl.arange(0, BL)
    l_mask = l < width

    # For each output position l, the conv1d (valid, no padding) reads
    # x[b, ic, l + k] for k in [0, kernel_size)
    # We compute the full reduction over in_channels and kernel_size.
    result = tl.zeros((BL,), dtype=tl.float32)
    for ic in range(in_channels):
        for k in range(kernel_size):
            # load x[b, ic, l + k]
            idx = l + k
            x_mask = (idx < width) & (l < width)
            x_val = tl.load(x_ptr + (b * in_channels + ic) * width + idx,
                            mask=x_mask, other=0.0)
            # load weight[oc, ic, k]
            w_val = tl.load(weight_ptr + (oc * in_channels + ic) * kernel_size + k)
            result += x_val * w_val

    # add conv bias
    cb = tl.load(conv_bias_ptr + oc)
    result += cb

    # maximum with bias[oc, 0]
    b_val = tl.load(bias_ptr + oc)
    result = tl.maximum(result, b_val)

    tl.store(out_ptr + (b * out_channels + oc) * width + l, result, mask=l_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.width = 256

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_channels, self.width),
                          device=x.device, dtype=x.dtype)
        BL = 256
        grid = (x.shape[0], self.out_channels)
        _conv1d_maximum_kernel[grid](
            x, self.conv.weight, self.conv.bias, self.bias, out,
            x.shape[0], self.in_channels, self.out_channels, self.width,
            self.kernel_size, BL,
        )
        return out
