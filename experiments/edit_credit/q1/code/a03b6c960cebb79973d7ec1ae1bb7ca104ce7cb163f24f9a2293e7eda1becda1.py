import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_max_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # tanh via exp: tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
    ex2 = tl.exp(2.0 * x)
    tanh_x = (ex2 - 1.0) / (ex2 + 1.0)
    res = tl.maximum(tanh_x, 0.5)
    tl.store(Y + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_max_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
