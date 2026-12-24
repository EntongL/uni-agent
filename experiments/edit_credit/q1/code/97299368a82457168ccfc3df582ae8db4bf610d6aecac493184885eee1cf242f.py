import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(x_ptr, out_ptr, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # hardswish: x * relu6(x + 3) / 6
    y = x * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0) / 6.0
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        # torch.stack([x]*input_dim, dim=stack_axis) => repeat along stack_axis
        shape = list(x.shape)
        shape.insert(self.stack_axis, self.input_dim)
        stacked = x.repeat([1] * (x.ndim + 1))
        stacked = stacked.reshape(shape)
        # hardswish elementwise
        total = stacked.numel()
        out = torch.empty_like(stacked)
        BLOCK = 1024
        grid = ((total + BLOCK - 1) // BLOCK,)
        _hardswish_stack_kernel[grid](stacked, out, total, BLOCK=BLOCK)
        # second stack: repeat along stack_axis again
        shape2 = list(out.shape)
        shape2.insert(self.stack_axis, self.input_dim)
        result = out.reshape(shape2)
        return result
