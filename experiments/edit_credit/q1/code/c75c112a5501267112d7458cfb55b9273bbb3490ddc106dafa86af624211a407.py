import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_max_kernel(x_ptr, weight_ptr, bias_ptr, convbias_ptr, out_ptr,
                        width,
                        IN_CHANNELS: tl.constexpr,
                        OUT_CHANNELS: tl.constexpr,
                        KERNEL_SIZE: tl.constexpr,
                        BLOCK_W: tl.constexpr):
    batch = tl.program_id(0)
    oc = tl.program_id(1)

    # weight shape: (out_channels, in_channels, kernel_size)
    w = tl.load(weight_ptr + oc * IN_CHANNELS * KERNEL_SIZE
                + tl.arange(0, IN_CHANNELS) * KERNEL_SIZE
                + tl.arange(0, KERNEL_SIZE)[None, :])

    cb = tl.load(convbias_ptr + oc)
    mb = tl.load(bias_ptr + oc)

    x_base = x_ptr + batch * IN_CHANNELS * width

    for w0 in range(0, width, BLOCK_W):
        cols = w0 + tl.arange(0, BLOCK_W)
        mask = cols < width
        acc = tl.zeros((BLOCK_W,), dtype=x_ptr.dtype.element_ty) + cb
        for k in tl.static_range(KERNEL_SIZE):
            idx = cols + k - 1
            xmask = mask & (idx >= 0) & (idx < width)
            xv = tl.load(x_base + tl.arange(0, IN_CHANNELS) * width + idx[None, :],
                         mask=xmask[None, :], other=0.0)
            acc += tl.sum(w * xv, axis=0)
        res = tl.maximum(acc, mb)
        tl.store(out_ptr + batch * OUT_CHANNELS * width + oc * width + cols,
                 res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = kernel_size

    def forward(self, x):
        out = torch.empty((x.shape[0], self._out_channels, x.shape[2]),
                          device=x.device, dtype=x.dtype)
        grid = (x.shape[0], self._out_channels)
        _conv1d_max_kernel[grid](
            x, self.conv.weight, self.bias, self.conv.bias, out,
            x.shape[2],
            IN_CHANNELS=self._in_channels,
            OUT_CHANNELS=self._out_channels,
            KERNEL_SIZE=self._kernel_size,
            BLOCK_W=64,
        )
        return out
