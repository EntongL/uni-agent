import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(X, Out, width, out_width, pad, BLOCK: tl.constexpr):
    # grid: (batch*channels,)
    pid = tl.program_id(0)
    # output width = width + 2*pad
    # for each output column j in [0, out_width):
    #   source column = clamp(j - pad, 0, width-1)
    row_base = pid * out_width
    cols = tl.arange(0, BLOCK)
    mask = cols < out_width
    # clamp the output column index to the source range
    src = tl.minimum(tl.maximum(cols - pad, 0), width - 1)
    vals = tl.load(X + pid * width + src, mask=mask, other=0)
    tl.store(Out + row_base + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        width = x.shape[2]
        out_width = width + 2 * self.padding_size
        out = torch.empty((x.shape[0], x.shape[1], out_width),
                          dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(out_width)
        grid = (x.shape[0] * x.shape[1],)
        _replication_pad1d_kernel[grid](x, out, width, out_width, self.padding_size,
                                        BLOCK=BLOCK)
        return out
