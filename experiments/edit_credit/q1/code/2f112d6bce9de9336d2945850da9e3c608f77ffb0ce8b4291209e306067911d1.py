import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    x_ptr, weight_ptr, out_ptr,
    pad_width, pad_height, value,
    batch, channels, height, width,
    BLOCK: tl.constexpr,
):
    # output shape: (batch, channels, height + 2*pad_height, width + 2*pad_width)
    out_h = height + 2 * pad_height
    out_w = width + 2 * pad_width
    total = batch * channels * out_h * out_w

    pid = tl.program_id(0)
    # loop tiles across the flattened output
    for base in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        # decode flat index into (b, c, oh, ow)
        ow = offs % out_w
        tmp = offs // out_w
        oh = tmp % out_h
        bc = tmp // out_h
        c = bc % channels
        b = bc // channels
        # input coordinates
        ih = oh - pad_height
        iw = ow - pad_width
        in_mask = mask & (ih >= 0) & (ih < height) & (iw >= 0) & (iw < width)
        # load x (padded value where out of bounds)
        x_flat = ((b * channels + c) * height + ih) * width + iw
        x_val = tl.load(x_ptr + x_flat, mask=in_mask, other=0.0)
        x_padded = tl.where(in_mask, x_val, value)
        # load weight
        w_flat = ((b * channels + c) * out_h + oh) * out_w + ow
        w_val = tl.load(weight_ptr + w_flat, mask=mask, other=0.0)
        # addcmul: x_padded + weight * x_padded
        result = x_padded + w_val * x_padded
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.batch = input_shape[0]
        self.channels = input_shape[1]
        self.height = input_shape[2]
        self.width = input_shape[3]

    def forward(self, x):
        out_h = self.height + 2 * self.pad_height
        out_w = self.width + 2 * self.pad_width
        out = torch.empty(
            (self.batch, self.channels, out_h, out_w),
            device=x.device, dtype=x.dtype,
        )
        BLOCK = 1024
        grid = (256,)
        _pad_addcmul_kernel[grid](
            x, self.weight, out,
            self.pad_width, self.pad_height, self.value,
            self.batch, self.channels, self.height, self.width,
            BLOCK=BLOCK,
        )
        return out
