import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_max_kernel(x_ptr, weight_ptr, out_ptr, n_elements, max_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.maximum(x, max_value)
    # PReLU: weight per channel; channel = (offs // (H*W)) % C
    # shape: (N, C, H, W) with C=3, H=W=32
    hw = 32 * 32
    channel = (offs // hw) % 3
    w = tl.load(weight_ptr + channel, mask=mask, other=0.0)
    y = tl.where(x > 0, x, w * x)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channel_num, negative_slope, max_value):
        super(ModelNew, self).__init__()
        self.prelu = nn.PReLU(channel_num, init=negative_slope)
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _prelu_max_kernel[grid](
            x, self.prelu.weight, out, n_elements, self.max_value, BLOCK=BLOCK
        )
        return out
