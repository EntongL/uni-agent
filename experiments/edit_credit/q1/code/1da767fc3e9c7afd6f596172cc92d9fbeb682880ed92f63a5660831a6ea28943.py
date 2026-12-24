import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_max_05_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # tanh(x) = 2 / (1 + exp(-2x)) - 1
    x2 = 2.0 * x
    expm1 = tl.exp(-x2)
    tanh_x = (1.0 - expm1) / (1.0 + expm1)
    res = tl.maximum(tanh_x, 0.5)
    tl.store(OUT + offs, res, mask=mask)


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
        _tanh_max_05_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
