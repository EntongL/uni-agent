import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(X, Out,
                            in_numel,
                            in_stride_axis,
                            out_stride_axis,
                            input_dim,
                            stack_axis,
                            BLOCK_SIZE: tl.constexpr):
    # x: contiguous 3D input.  out: final 5D tensor =
    #   stack(Hardswish(stack(x, input_dim, stack_axis)), input_dim, stack_axis).
    #
    # Decompose the contiguous input linear index into the stack-axis index k
    # and the flat "rest" offset rem = in_idx - k * in_stride_axis.
    #   out_idx = rem + k * (input_dim * out_stride_axis)
    # writes exactly the element the two stacks + broadcast produce.  Both
    # in_idx and out_idx are flat offsets into contiguous buffers, so every
    # load/store is in-bounds (the output is a contiguous superset).
    #
    # Fixed 256-program grid; each program loops over tiles with tl.num_programs.
    nprog = tl.num_programs(0)
    start = tl.program_id(0) * BLOCK_SIZE
    for base in range(start, in_numel, nprog * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < in_numel

        if stack_axis == 0:
            k = offs // in_stride_axis
        elif stack_axis == 1:
            k = (offs // in_stride_axis) % input_dim
        else:
            k = (offs // in_stride_axis) % input_dim

        rem = offs - k * in_stride_axis
        out_off = rem + k * (input_dim * out_stride_axis)

        x = tl.load(X + offs, mask=mask)
        x = tl.maximum(x + 3.0, 0.0)
        x = tl.minimum(x, 6.0)
        y = x * x / 6.0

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
        in_shape = x.shape
        in_ndim = x.ndim

        out_shape = list(in_shape)
        out_shape.insert(stack_axis + 1, input_dim)
        out_shape.insert(stack_axis, input_dim)
        out_shape = tuple(out_shape)

        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        # Leading stride of the inserted dims (contiguous layout).
        in_stride_axis = 1
        for d in range(stack_axis + 1, in_ndim):
            in_stride_axis *= in_shape[d]
        out_stride_axis = 1
        for d in range(stack_axis + 1, len(out_shape)):
            out_stride_axis *= out_shape[d]

        in_numel = x.numel()
        BLOCK_SIZE = 256
        nprog = 256
        _hardswish_stack_kernel[(nprog,)](
            x, out,
            in_numel,
            in_stride_axis,
            out_stride_axis,
            input_dim,
            stack_axis,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
