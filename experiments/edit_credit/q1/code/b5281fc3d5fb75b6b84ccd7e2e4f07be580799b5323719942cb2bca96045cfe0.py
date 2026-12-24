import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch_size, in_channels, out_channels, width, kernel_size,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)

    # output position range for this kernel_size, stride=1, padding=0
    out_width = width - kernel_size + 1

    w_off = tl.arange(0, BLOCK_W)
    w_mask = w_off < out_width

    # For each output position p, sum over in_channels and kernel_size
    # y[b, oc, p] = sum_ic sum_k weight[oc, ic, k] * softplus(x[b, ic, p + k]) + bias[oc]
    # weight shape: (out_channels, in_channels, kernel_size)
    # x shape: (batch_size, in_channels, width)

    # Load weight for this output channel: (in_channels, kernel_size)
    # We'll iterate over in_channels and kernel_size
    result = tl.zeros((BLOCK_W,), dtype=tl.float32)

    for ic in range(in_channels):
        for k in range(kernel_size):
            # x[b, ic, p + k] for p in [0, out_width)
            x_vals = tl.load(x_ptr + b * in_channels * width + ic * width + (w_off + k),
                             mask=w_mask, other=0.0)
            # softplus: log(1 + exp(x))
            sp = tl.log(1.0 + tl.exp(x_vals))
            # weight[oc, ic, k]
            w_val = tl.load(weight_ptr + oc * in_channels * kernel_size + ic * kernel_size + k)
            result += w_val * sp

    # add bias
    bias_val = tl.load(bias_ptr + oc)
    result += bias_val

    tl.store(out_ptr + b * out_channels * out_width + oc * out_width + w_off,
             result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size = x.shape[0]
        in_channels = x.shape[1]
        width = x.shape[2]
        out_width = width - self.kernel_size + 1
        out = torch.empty((batch_size, self.out_channels, out_width),
                          device=x.device, dtype=torch.float32)

        BLOCK_W = 256
        grid = (batch_size, self.out_channels)

        _softplus_conv1d_kernel[grid](
            x, self.conv1d.weight, self.bias, out,
            batch_size, in_channels, self.out_channels, width, self.kernel_size,
            BLOCK_W=BLOCK_W,
        )
        return out
