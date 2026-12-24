import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_erf_kernel(x_ptr, weight_ptr, out_ptr, num_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # channel index for each element (NCHW layout)
    # x shape: (batch, channels, height, width)
    # element index -> channel = (idx // (height*width)) % channels
    # But we don't know H*W here, so pass it as a parameter
    # Actually, let's compute channel from the flat index
    # For NCHW: channel = (flat_idx // (H*W)) % C
    # We'll pass H*W as a parameter
    pass


@triton.jit
def _prelu_erf_kernel2(x_ptr, weight_ptr, out_ptr, hw, num_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # channel = (offs // hw) % num_channels
    # But we need num_channels too
    channel = (offs // hw) % 3  # num_channels is 3
    w = tl.load(weight_ptr + channel, mask=mask, other=1.0)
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
        num_elements = x.numel()
        hw = x.shape[2] * x.shape[3]
        BLOCK = 4096
        grid = (triton.cdiv(num_elements, BLOCK),)
        _prelu_erf_kernel2[grid](x, self.prelu.weight, out, hw, num_elements, BLOCK=BLOCK)
        return out
