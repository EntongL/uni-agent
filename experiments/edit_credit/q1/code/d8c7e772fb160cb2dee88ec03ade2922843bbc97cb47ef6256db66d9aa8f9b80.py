import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_mul_kernel(x_ptr, mult_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, 0.0), 6.0)
    # multiplier shape (1, C, 1, 1); channel index for element at flat offset
    # layout: (N, C, H, W) -> channel = (offset // (H*W)) % C
    HW = 64 * 64
    C = 32
    channel = (offs // HW) % C
    m = tl.load(mult_ptr + channel, mask=mask, other=0.0)
    y = x * m
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, multiplier_shape):
        super().__init__()
        self.relu6 = nn.ReLU6()
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _relu6_mul_kernel[grid](
            x, self.multiplier, out, n_elements, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
