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
        # x: [batch, H, W]. First stack replicates x input_dim times along axis 0.
        hs = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        _hardswish_kernel[grid](x, hs, n, BLOCK=block)
        # Replicate hs input_dim times along axis 0 (equivalent to the two
        # torch.stack operations in the reference: stack twice then hardswish).
        result = torch.stack([hs] * self.input_dim, dim=self.stack_axis)
        return result
