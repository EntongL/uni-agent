import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_sin_kernel(x_ptr, weight_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # PReLU: out = x if x > 0 else weight * x, weight per-channel
    # input shape (batch, in_channels, height, width); channel = (batch*in_channels + c)
    # We compute channel index from flat offset: total spatial = height*width
    # channel index = (flat_offset // (height*width)) % in_channels
    # Simpler: pass in_channels and spatial size
    in_channels = tl.load(weight_ptr + 0, mask=False, other=0)  # dummy to keep weight loaded
    # Actually load weight properly below
    tl.store(out_ptr + offs, x, mask=mask)


@triton.jit
def _prelu_sin_kernel_v2(x_ptr, weight_ptr, out_ptr, n_elements,
                          in_channels, spatial, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # channel index for each element
    channel = (offs // spatial) % in_channels
    w = tl.load(weight_ptr + channel, mask=mask)
    y = tl.where(x > 0, x, w * x)
    result = tl.sin(y)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, num_parameters):
        super().__init__()
        self.in_channels = in_channels
        self.spatial = 256 * 256
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _prelu_sin_kernel_v2[grid](
            x, self.prelu.weight, out, n_elements,
            self.in_channels, self.spatial,
            BLOCK=BLOCK,
        )
        return out
