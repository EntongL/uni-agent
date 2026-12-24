import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch, in_channels, out_channels, length,
    kernel_size, stride, dilation, pad_width,
    BLOCK_L: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_o = tl.program_id(1)
    pid_l = tl.program_id(2)

    l0 = pid_l * BLOCK_L
    l_offs = l0 + tl.arange(0, BLOCK_L)
    l_mask = l_offs < length

    # output channel index
    oc = pid_o

    # weight for this output channel: [in_channels, kernel_size]
    # w layout: [out_channels, in_channels, kernel_size]
    ic_offs = tl.arange(0, in_channels)
    k_offs = tl.arange(0, kernel_size)

    # load weight [in_channels, kernel_size]
    w = tl.load(w_ptr + oc * in_channels * kernel_size
                + ic_offs[:, None] * kernel_size
                + k_offs[None, :])

    # accumulate over in_channels and kernel
    acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
    for ic in range(in_channels):
        for k in range(kernel_size):
            # input position: (l * stride) - pad_width + k * dilation
            in_pos = l_offs * stride - pad_width + k * dilation
            in_mask = (in_pos >= 0) & (in_pos < length) & l_mask
            xv = tl.load(x_ptr + pid_b * in_channels * length
                         + ic * length + in_pos,
                         mask=in_mask, other=0.0)
            wv = tl.load(w_ptr + oc * in_channels * kernel_size
                         + ic * kernel_size + k)
            acc += xv * wv

    bias = tl.load(b_ptr + oc)
    result = acc + bias

    tl.store(out_ptr + pid_b * out_channels * length
             + oc * length + l_offs,
             result, mask=l_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, pad_width):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.pad_width = pad_width
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.bias = nn.Parameter(torch.randn(out_channels))

    def forward(self, x):
        batch, in_channels, length = x.shape
        out = torch.empty((batch, self.out_channels, length),
                          device=x.device, dtype=torch.float32)
        BLOCK_L = 128
        grid = (batch, self.out_channels, (length + BLOCK_L - 1) // BLOCK_L)
        _pad_conv1d_kernel[grid](
            x, self.weight, self.bias, out,
            batch, in_channels, self.out_channels, length,
            self.kernel_size, self.stride, self.dilation, self.pad_width,
            BLOCK_L=BLOCK_L,
        )
        return out
