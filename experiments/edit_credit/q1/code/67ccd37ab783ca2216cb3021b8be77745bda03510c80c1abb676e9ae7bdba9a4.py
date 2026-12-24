import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    x_channels, extra, spatial, channels, divisor,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n_out = channels * spatial
    # loop tiles with num_programs
    num_prog = tl.num_programs(0)
    for base in range(pid * BLOCK, n_out, num_prog * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < n_out
        c = idx // spatial
        s = idx % spatial
        # region 0: x / divisor
        x_c = c - x_channels
        x_val = tl.load(x_ptr + (x_c * spatial + s), mask=(c < x_channels) & mask, other=0.0)
        x_val = x_val / divisor
        # region 1: tensor1 (extra channels)
        t1_val = tl.load(t1_ptr + (c - x_channels), mask=(c >= x_channels) & (c < x_channels + extra) & mask, other=0.0)
        # region 2: tensor2 (extra channels)
        t2_val = tl.load(t2_ptr + (c - x_channels - extra), mask=(c >= x_channels + extra) & mask, other=0.0)
        result = tl.where(c < x_channels, x_val,
                          tl.where(c < x_channels + extra, t1_val, t2_val))
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        x_channels = x.shape[1]
        spatial = x.shape[2] * x.shape[3]
        extra = self.channels - x_channels
        out = torch.empty((x.shape[0], self.channels, x.shape[2], x.shape[3]), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (256,)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            x_channels, extra, spatial, self.channels, self.divisor,
            BLOCK=BLOCK,
        )
        return out
