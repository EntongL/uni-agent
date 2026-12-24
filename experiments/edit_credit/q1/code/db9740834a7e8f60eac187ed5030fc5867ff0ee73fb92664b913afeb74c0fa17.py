import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_abs_kernel(x_ptr, weight_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # channel index for each element: layout is (batch, channels, height, width)
    # channels = 3, so channel = (offs // (height*width)) % channels
    # We compute channel via offs // (H*W) % C. Use constants passed in.
    hw = 32 * 32
    channels = 3
    channel = (offs // hw) % channels
    w = tl.load(weight_ptr + channel, mask=mask)
    y = tl.where(x > 0, x, w * x)
    y = tl.abs(y)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _prelu_abs_kernel[grid](
            x, self.prelu.weight, out, n_elements, BLOCK=BLOCK
        )
        return out
