import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_silu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
    e2x = tl.exp(2.0 * x)
    t = (e2x - 1.0) / (e2x + 1.0)
    # silu(t) = t * sigmoid(t) = t / (1 + exp(-t))
    y = t / (1.0 + tl.exp(-t))
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_silu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
