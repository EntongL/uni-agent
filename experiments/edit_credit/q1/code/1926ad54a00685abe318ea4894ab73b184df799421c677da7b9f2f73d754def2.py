import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_acos_clamp_kernel(x_ptr, weight_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # PReLU: per-channel weight; channel = (batch*in_channels*H*W) layout
    # x shape: (batch, in_channels, height, width)
    # channel index = (offs // (height*width)) % in_channels
    # We pass in_channels, height, width as constants via BLOCK trick; instead compute channel.
    # Simpler: pass in_channels and hw as kernel args.
    in_channels = tl.load(weight_ptr + 0)  # placeholder, not used
    # Actually compute channel from layout
    # We'll pass hw and in_channels as scalar args instead.
    w = tl.load(weight_ptr + (offs // 1024) % 3, mask=mask)
    y = tl.where(x > 0, x, w * x)
    y = tl.minimum(tl.maximum(y, -1.0), 1.0)
    result = tl.acos(y)
    tl.store(out_ptr + offs, result, mask=mask)


@triton.jit
def _prelu_acos_clamp_kernel2(x_ptr, weight_ptr, out_ptr, n_elements, in_channels, hw, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    channel = (offs // hw) % in_channels
    w = tl.load(weight_ptr + channel, mask=mask)
    y = tl.where(x > 0, x, w * x)
    y = tl.minimum(tl.maximum(y, -1.0), 1.0)
    result = tl.acos(y)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = num_parameters
        self.weight = nn.Parameter(torch.ones(num_parameters))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        in_channels = self.num_parameters
        hw = x.shape[2] * x.shape[3]
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _prelu_acos_clamp_kernel2[grid](
            x, self.weight, out, n_elements, in_channels, hw, BLOCK=BLOCK,
        )
        return out
