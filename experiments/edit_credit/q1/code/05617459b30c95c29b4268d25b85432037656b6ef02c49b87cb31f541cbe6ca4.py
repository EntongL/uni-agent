import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_prelu_kernel(x_ptr, weight_ptr, out_ptr,
                      N, C, H, W,
                      max_value,
                      BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)  # each program handles one (n, c, h) row over W
    # decompose row into n, c, h
    h = row % H
    nc = row // H
    c = nc % C
    n = nc // C

    base = (n * C + c) * H * W + h * W
    weight_c = tl.load(weight_ptr + c)
    for w0 in range(0, W, BLOCK_SIZE):
        offsets = w0 + tl.arange(0, BLOCK_SIZE)
        mask = offsets < W
        x = tl.load(x_ptr + base + offsets, mask=mask)
        val = tl.maximum(x, max_value)
        y = tl.where(val < 0, val * weight_c, val)
        tl.store(out_ptr + base + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channel_num, negative_slope, max_value):
        super(ModelNew, self).__init__()
        self.channel_num = channel_num
        self.weight = nn.Parameter(torch.full((channel_num,), negative_slope, dtype=torch.float32))
        self.max_value = max_value

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        rows = N * C * H
        BLOCK_SIZE = 32
        _max_prelu_kernel[(rows,)](x, self.weight, out, N, C, H, W, self.max_value,
                                   BLOCK_SIZE=BLOCK_SIZE)
        return out
