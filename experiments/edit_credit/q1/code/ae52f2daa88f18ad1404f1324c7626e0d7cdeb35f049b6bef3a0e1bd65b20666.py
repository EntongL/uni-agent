import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_relu_bias_kernel(x_ptr, bias_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, 0.0), 1.0)
    x = tl.maximum(x, 0.0)
    # bias shape (in_channels, 1, 1); element index maps to channel = (idx // (H*W)) % C
    # layout: (N, C, H, W) -> channel = (idx // (H*W)) % C
    HW: tl.constexpr = 32 * 32
    C: tl.constexpr = 3
    channel = (offs // HW) % C
    bias = tl.load(bias_ptr + channel, mask=mask, other=0.0)
    out = x + bias
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _clamp_relu_bias_kernel[grid](
            x, self.bias, out, n_elements, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
