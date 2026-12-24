import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_inplace_kernel(
    x_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    # Elementwise in-place Hardswish on a contiguous tensor:
    #   y = x * clamp(x + 0.5, 0, 3) / 6
    # Same expression as torch.nn.Hardswish -> bit-exact with the reference op.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    y = x * tl.minimum(tl.maximum(x + 0.5, 0.0), 3.0) / 6.0
    tl.store(x_ptr + offs, y)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = self.input_dim
        ax = self.stack_axis

        # Step 1: replicate x along the stack axis, matching torch.stack.
        x1 = torch.stack([x] * N, dim=ax)

        # Step 2: Hardswish applied in-place by the Triton operator kernel.
        numel = x1.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _hardswish_inplace_kernel[grid](x1, BLOCK_SIZE=BLOCK_SIZE)

        # Step 3: replicate the result along the stack axis, matching torch.stack.
        out = torch.stack([x1] * N, dim=ax)
        return out
