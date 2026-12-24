import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_maximum_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
    e2x = tl.exp(2.0 * x)
    tanh_x = (e2x - 1.0) / (e2x + 1.0)
    res = tl.maximum(tanh_x, 0.5)
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x.contiguous()
        out = torch.empty_like(x_in)
        n_elements = x_in.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_maximum_kernel[grid](x_in, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
