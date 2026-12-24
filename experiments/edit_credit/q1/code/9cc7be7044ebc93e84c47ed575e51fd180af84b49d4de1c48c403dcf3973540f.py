import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_isnan_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_channels, out_channels, width,
    kernel_size, stride, padding, dilation,
    IN_CHANNELS: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # each program handles one out_channel, loops over batches
    oc = tl.program_id(0)

    # output width
    out_width = (width + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

    for batch in range(batch_size):
        for w0 in range(0, out_width, BLOCK_W):
            w_off = w0 + tl.arange(0, BLOCK_W)
            w_mask = w_off < out_width
            acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
            for k in range(kernel_size):
                in_pos = (w0 + k * dilation) - padding
                ic = tl.arange(0, IN_CHANNELS)
                x_val = tl.load(x_ptr + batch * in_channels * width + ic * width + in_pos)
                w_val = tl.load(w_ptr + oc * in_channels * kernel_size + ic * kernel_size + k)
                acc += tl.sum(x_val * w_val)
            bias = tl.load(b_ptr + oc)
            result = acc + bias
            is_nan = result != result
            tl.store(out_ptr + batch * out_channels * out_width + oc * out_width + w_off,
                     is_nan.to(tl.int8), mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x):
        out_width = (x.shape[2] + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        out = torch.empty((x.shape[0], self.out_channels, out_width), dtype=torch.int8, device=x.device)
        grid = (self.out_channels,)
        _conv1d_isnan_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, out,
            x.shape[0], self.in_channels, self.out_channels, x.shape[2],
            self.kernel_size, self.stride, self.padding, self.dilation,
            IN_CHANNELS=self.in_channels,
            BLOCK_W=64,
        )
        return out.to(torch.bool)
