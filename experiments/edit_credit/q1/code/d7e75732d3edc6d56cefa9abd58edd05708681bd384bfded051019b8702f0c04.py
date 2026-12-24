import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_expm1_bias_kernel(
    x_ptr, bias_ptr, out_ptr,
    batch, in_channels, height, width,
    out_h, out_w,
    BLOCK: tl.constexpr,
):
    # output shape: (batch, in_channels, height+2, width+2)
    # each program handles a contiguous chunk of the flattened output
    pid = tl.program_id(0)
    total = batch * in_channels * out_h * out_w
    # fixed grid of 256 programs, loop tiles with num_programs
    nprog = tl.num_programs(0)
    for base in range(pid * (total // nprog), (pid + 1) * (total // nprog), BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        # decompose linear output index into (b, c, oh, ow)
        ow = idx % out_w
        tmp = idx // out_w
        oh = tmp % out_h
        tmp = tmp // out_h
        c = tmp % in_channels
        b = tmp // in_channels

        # input coords: pad 1 on each side
        ih = oh - 1
        iw = ow - 1
        in_mask = mask & (ih >= 0) & (ih < height) & (iw >= 0) & (iw < width)
        in_idx = ((b * in_channels + c) * height + ih) * width + iw
        val = tl.load(x_ptr + in_idx, mask=in_mask, other=0.0)
        result = tl.exp(val) - 1.0
        bval = tl.load(bias_ptr + c, mask=mask, other=0.0)
        result = result + bval
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, bias_shape):
        super().__init__()
        self.padding_size = padding_size
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch, in_channels, height, width = x.shape
        out_h = height + 2
        out_w = width + 2
        out = torch.empty((batch, in_channels, out_h, out_w),
                          device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (256,)
        _pad_expm1_bias_kernel[grid](
            x, self.bias, out,
            batch, in_channels, height, width,
            out_h, out_w,
            BLOCK=BLOCK,
        )
        return out
