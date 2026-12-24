import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_maximum_kernel(x_ptr, y_ptr, out_ptr,
                                      channels, repeat_times, hw,
                                      num_rows, TILE: tl.constexpr):
    row = tl.program_id(0)
    # row indexes into output rows: batch * out_channels
    # out_channel = row % (channels * repeat_times)
    # batch = row // (channels * repeat_times)
    out_channels = channels * repeat_times
    batch = row // out_channels
    out_ch = row % out_channels
    # source channel in x: for repeat_interleave along dim=1
    # x has shape [batch, channels, hw]
    # y has shape [batch, channels * repeat_times, hw]
    # out[batch, out_ch, :] = max(x[batch, out_ch // repeat_times, :], y[batch, out_ch, :])
    src_ch = out_ch // repeat_times

    x_base = (batch * channels + src_ch) * hw
    y_base = row * hw

    for off in range(0, hw, TILE):
        cols = off + tl.arange(0, TILE)
        mask = cols < hw
        x_val = tl.load(x_ptr + x_base + cols, mask=mask, other=0.0)
        y_val = tl.load(y_ptr + y_base + cols, mask=mask, other=0.0)
        result = tl.maximum(x_val, y_val)
        tl.store(out_ptr + y_base + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times, dim):
        super().__init__()
        self.repeat_times = repeat_times
        self.dim = dim

    def forward(self, x, y):
        out = torch.empty_like(y)
        batch_size = x.shape[0]
        channels = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        num_rows = batch_size * channels * self.repeat_times
        TILE = 1024
        grid = (num_rows,)
        _repeat_interleave_maximum_kernel[grid](
            x, y, out,
            channels, self.repeat_times, hw,
            num_rows,
            TILE=TILE,
        )
        return out
