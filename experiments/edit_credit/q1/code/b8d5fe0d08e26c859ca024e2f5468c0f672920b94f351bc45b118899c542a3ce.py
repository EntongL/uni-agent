import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    width, out_channels, kernel_size,
    stride, padding, dilation,
    BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    oc = tl.program_id(1)
    w_idx = tl.arange(0, BLOCK_W)
    w_mask = w_idx < width
    # input position for output column w_idx: x_pos = w_idx*stride - padding + dilation*k
    x_pos = w_idx * stride - padding
    for k in range(kernel_size):
        xp = x_pos + dilation * k
        x_mask = w_mask & (xp >= 0) & (xp < width)
        x_val = tl.load(x_ptr + n * width + xp, mask=x_mask, other=0.0)
        w_val = tl.load(w_ptr + oc * kernel_size + k)
        out_val = x_val * w_val
        # accumulate
        if k == 0:
            acc = out_val
        else:
            acc += out_val
    bias = tl.load(b_ptr + oc)
    acc = acc + bias
    acc = tl.math.round(acc)
    tl.store(out_ptr + n * out_channels * width + oc * width + w_idx,
             acc, mask=w_mask)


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
        self.register_buffer('weight', torch.empty(out_channels, in_channels // groups, kernel_size))
        self.register_buffer('bias', torch.empty(out_channels) if bias else torch.empty(0))

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_channels, x.shape[2]),
                          device=x.device, dtype=x.dtype)
        n = x.shape[0]
        width = x.shape[2]
        BLOCK_W = 256
        grid = (n, self.out_channels)
        _conv1d_kernel[grid](
            x, self.weight, self.bias, out,
            width, self.out_channels, self.kernel_size,
            self.stride, self.padding, self.dilation,
            BLOCK_W=BLOCK_W,
        )
        return out
