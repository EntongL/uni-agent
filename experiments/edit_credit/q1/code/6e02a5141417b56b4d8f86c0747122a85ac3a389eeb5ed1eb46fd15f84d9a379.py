import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_chain_kernel(
    x_ptr,
    weight1_ptr,
    weight2_ptr,
    out_ptr,
    n_elements,
    channel_stride,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    channel = offs // channel_stride
    w1 = tl.load(weight1_ptr + channel, mask=mask, other=1.0)
    w2 = tl.load(weight2_ptr + channel, mask=mask, other=1.0)
    y1 = tl.where(x > 0, x, w1 * x)
    y2 = tl.where(y1 > 0, y1, w2 * y1)
    tl.store(out_ptr + offs, y2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.weight1 = nn.Parameter(torch.ones(num_parameters))
        self.weight2 = nn.Parameter(torch.ones(num_parameters))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        if x.dim() >= 2:
            channel_stride = x.numel() // x.shape[1]
        else:
            channel_stride = 1
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _prelu_chain_kernel[grid](
            x, self.weight1, self.weight2, out, n_elements, channel_stride,
            BLOCK=BLOCK,
        )
        return out
