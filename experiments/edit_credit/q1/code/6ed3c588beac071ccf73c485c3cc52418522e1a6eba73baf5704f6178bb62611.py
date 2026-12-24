import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(x_ptr, out_ptr,
                                   batch, in_channels, height, width,
                                   kh, kw,
                                   BLOCK: tl.constexpr):
    # each program handles one (batch, channel) plane
    plane = tl.program_id(0)
    b = plane // in_channels
    c = plane % in_channels

    out_h = height - kh + 1
    out_w = width - kw + 1

    base = x_ptr + (b * in_channels + c) * height * width

    # iterate over output rows
    for oh in range(0, out_h):
        # load the kernel window rows: kh rows, each of width
        # process output columns in blocks
        for ow0 in range(0, out_w, BLOCK):
            ow_off = ow0 + tl.arange(0, BLOCK)
            ow_mask = ow_off < out_w
            # gather max over kh x kw window
            # for each of kh rows, load kw values and reduce
            # We'll compute max across the window for each output col
            result = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
            for ih in range(0, kh):
                # load row oh+ih, columns ow0 .. ow0+BLOCK+kw-1
                col_off = ow_off[:, None] + tl.arange(0, kw)[None, :]
                col_mask = ow_mask[:, None] & (tl.arange(0, kw)[None, :] < kw)
                vals = tl.load(base + ((oh + ih) * width + col_off),
                               mask=col_mask, other=float('-inf'))
                row_max = tl.max(vals, axis=1)
                result = tl.maximum(result, row_max)
            # apply leakyrelu (negative_slope=0.01) then elu (alpha=1)
            # leakyrelu: x if x > 0 else 0.01 * x
            lr = tl.where(result > 0, result, 0.01 * result)
            # elu: x if x > 0 else exp(x) - 1
            elu = tl.where(lr > 0, lr, tl.exp(lr) - 1)
            out_idx = (b * in_channels + c) * out_h * out_w + oh * out_w + ow_off
            tl.store(out_ptr + out_idx, elu, mask=ow_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)

    def forward(self, x):
        batch, in_ch, height, width = x.shape
        kh, kw = self.kernel_size
        out_h = height - kh + 1
        out_w = width - kw + 1
        out = torch.empty((batch, in_ch, out_h, out_w), device=x.device, dtype=x.dtype)
        grid = (batch * in_ch,)
        _maxpool_leakyrelu_elu_kernel.grid(grid)(
            x, out, batch, in_ch, height, width, kh, kw,
            BLOCK=256,
        )
        return out
