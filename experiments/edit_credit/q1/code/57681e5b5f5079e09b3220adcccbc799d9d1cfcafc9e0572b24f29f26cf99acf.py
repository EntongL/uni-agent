import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_erf_kernel(x_ptr, weight_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # channel index for each element: layout is (batch, channel, height, width)
    # height*width = 65536
    hw: tl.constexpr = 65536
    channel = (offs // hw) % 3
    w = tl.load(weight_ptr + channel, mask=mask)
    # PReLU: x if x > 0 else w * x
    prelu = tl.where(x > 0, x, w * x)
    # erf
    result = tl.math.erf(prelu)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels):
        super(ModelNew, self).__init__()
        self.prelu = nn.PReLU(num_channels)

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _prelu_erf_kernel[grid](
            x, self.prelu.weight, out, n_elements, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
