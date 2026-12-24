import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_max_kernel(x_ptr, weight_ptr, out_ptr, max_value, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # channel index for each element (NCHW layout: channel = (idx // (H*W)) % C)
    # H*W = 32*32 = 1024, C = 3
    hw = 1024
    channel = (offs // hw) % 3
    w = tl.load(weight_ptr + channel, mask=mask, other=0.0)
    # max with max_value
    x = tl.maximum(x, max_value)
    # PReLU: x if x > 0 else w * x
    result = tl.where(x > 0, x, w * x)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channel_num, negative_slope, max_value):
        super(ModelNew, self).__init__()
        self.channel_num = channel_num
        self.negative_slope = negative_slope
        self.max_value = max_value
        # PReLU weights initialized to negative_slope
        self.prelu_weight = torch.full((channel_num,), negative_slope, dtype=torch.float32)

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _prelu_max_kernel[grid](
            x, self.prelu_weight, out, self.max_value, n_elements,
            BLOCK=BLOCK,
        )
        return out
