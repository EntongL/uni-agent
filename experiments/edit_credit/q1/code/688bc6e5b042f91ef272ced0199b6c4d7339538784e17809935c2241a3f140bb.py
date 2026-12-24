import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < numel
    x = tl.load(x_ptr + off, mask=mask, other=0.0)
    y = x * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0) / 6.0
    tl.store(out_ptr + off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # torch.stack([x] * input_dim, dim=stack_axis) -> shape with input_dim
        # repeated along stack_axis; then hardswish; then stack again along
        # stack_axis (input_dim more repeats).
        stacked = torch.stack([x] * self.input_dim, dim=self.stack_axis)
        numel = stacked.numel()
        out = torch.empty(stacked.shape, dtype=stacked.dtype, device=stacked.device)
        BLOCK = 1024
        grid = (256,)
        _hardswish_stack_kernel[grid](
            stacked, out, numel, BLOCK=BLOCK,
            num_warps=4,
        )
        return torch.stack([out] * self.input_dim, dim=self.stack_axis)
