import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, out_ptr, w_ptr, num_channels, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK
    mask = offset < n_elements
    idx = tl.arange(0, BLOCK)
    linear_idx = offset + idx
    flat = tl.minimum(linear_idx, n_elements - 1)
    channel = flat % num_channels
    x = tl.load(x_ptr + flat, mask=mask, other=0.0)
    w = tl.load(w_ptr + channel, mask=mask, other=0.0)
    y = tl.where(x > 0, x, w * x)
    tl.store(out_ptr + linear_idx, y, mask=mask)


@triton.jit
def _prelu_fused_kernel(x_ptr, out_ptr, w1_ptr, w2_ptr, num_channels, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK
    mask = offset < n_elements
    idx = tl.arange(0, BLOCK)
    flat = tl.minimum(offset + idx, n_elements - 1)
    channel = flat % num_channels
    x = tl.load(x_ptr + flat, mask=mask, other=0.0)
    w1 = tl.load(w1_ptr + channel, mask=mask, other=0.0)
    w2 = tl.load(w2_ptr + channel, mask=mask, other=0.0)
    y1 = tl.where(x > 0, x, w1 * x)
    y2 = tl.where(y1 > 0, y1, w2 * y1)
    tl.store(out_ptr + (offset + idx), y2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        x = x.contiguous()
        num_channels = self.prelu1.weight.shape[0]
        n_elements = x.numel()
        out = torch.empty_like(x)
        BLOCK = 256
        grid = (1,)
        _prelu_fused_kernel[grid](
            x, out,
            self.prelu1.weight, self.prelu2.weight,
            num_channels, n_elements,
            BLOCK=BLOCK,
        )
        return out
