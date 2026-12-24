import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    hs = x * tl.maximum(x + 3.0, 0.0) * tl.minimum(6.0 - x, 6.0) / 6.0
    tl.store(Out + offs, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape
        self.hardswish = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # First stack: [x] * input_dim along stack_axis
        stacked = torch.stack([x] * self.input_dim, dim=self.stack_axis)

        # Hardswish via Triton on the stacked buffer
        n = stacked.numel()
        out = torch.empty_like(stacked)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _hardswish_kernel[grid](stacked, out, n, BLOCK_SIZE=BLOCK_SIZE)

        # Second stack
        return torch.stack([out] * self.input_dim, dim=self.stack_axis)
