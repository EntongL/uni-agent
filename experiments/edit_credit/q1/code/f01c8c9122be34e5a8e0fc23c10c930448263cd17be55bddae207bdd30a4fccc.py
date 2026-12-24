import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = x * tl.minimum(x + 3, 6) / 6
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # First stack: replicate x input_dim times along stack_axis.
        stacked = torch.stack([x] * self.input_dim, dim=self.stack_axis)
        # Apply hardswish elementwise via triton.
        hs = torch.empty_like(stacked)
        n = stacked.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        _hardswish_kernel[grid](stacked, hs, n, BLOCK=block)
        # Second stack: replicate the result input_dim times along stack_axis.
        result = torch.stack([hs] * self.input_dim, dim=self.stack_axis)
        return result
