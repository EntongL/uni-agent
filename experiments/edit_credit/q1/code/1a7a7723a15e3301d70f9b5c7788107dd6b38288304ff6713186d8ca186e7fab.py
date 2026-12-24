import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(X, Out,
                            in_numel,
                            input_dim,
                            stack_axis,
                            in_axis_stride,
                            out_axis_stride,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < in_numel

    x = tl.load(X + offs, mask=mask)
    x = tl.maximum(x + 3.0, 0.0)
    x = tl.minimum(x, 6.0)
    y = x * x / 6.0

    axis_off = (offs // in_axis_stride) % input_dim
    rem = offs - axis_off * in_axis_stride
    out_off = rem + axis_off * out_axis_stride
    tl.store(Out + out_off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        input_dim = self.input_dim
        stack_axis = self.stack_axis
        in_ndim = x.ndim
        in_shape = x.shape

        out_ndim = in_ndim + 2
        out_shape = list(in_shape)
        out_shape.insert(stack_axis + 1, input_dim)
        out_shape.insert(stack_axis, input_dim)
        out_shape = tuple(out_shape)

        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        in_axis_stride = 1
        for d in range(stack_axis + 1, in_ndim):
            in_axis_stride *= in_shape[d]
        out_axis_stride = 1
        for d in range(stack_axis + 1, out_ndim):
            out_axis_stride *= out_shape[d]

        in_numel = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(in_numel, BLOCK_SIZE),)
        _hardswish_stack_kernel[grid](
            x, out,
            in_numel,
            input_dim,
            stack_axis,
            in_axis_stride,
            out_axis_stride,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
