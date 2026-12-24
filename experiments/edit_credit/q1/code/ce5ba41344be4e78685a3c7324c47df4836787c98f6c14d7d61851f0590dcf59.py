import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch, in_channels, out_channels, width, ksize,
    BLOCK_W: tl.constexpr,
):
    # Each program handles one (batch, out_channel) row over the width axis.
    pid = tl.program_id(0)
    oc = pid % out_channels
    bn = pid // out_channels

    w_idx = tl.arange(0, BLOCK_W)
    w_mask = w_idx < width

    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for ic in range(in_channels):
        for k in range(ksize):
            # x[b, ic, w + k - (ksize-1)]
            x_off = (bn * in_channels + ic) * width + (w_idx + k - (ksize - 1))
            x_mask = w_mask & (w_idx + k - (ksize - 1) >= 0) & (w_idx + k - (ksize - 1) < width)
            xv = tl.load(x_ptr + x_off, mask=x_mask, other=0.0)
            wv = tl.load(w_ptr + (oc * in_channels + ic) * ksize + k)
            acc += xv * wv

    bias = tl.load(b_ptr + oc)
    acc += bias
    tl.store(out_ptr + (bn * out_channels + oc) * width + w_idx, acc.to(out_ptr.dtype.element_ty), mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_channels, x.shape[2]), device=x.device, dtype=x.dtype)
        weight = self.conv.weight
        bias = self.conv.bias
        width = x.shape[2]
        BLOCK_W = max(16, triton.next_power_of_2(width))
        grid = (x.shape[0] * self.out_channels,)
        _conv1d_kernel[grid](
            x, weight, bias, out,
            x.shape[0], self.in_channels, self.out_channels, width, self.kernel_size,
            BLOCK_W=BLOCK_W,
        )
        # add the module's extra bias (bias_shape broadcast over width)
        out += self.bias
        return out
