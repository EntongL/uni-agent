import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(X, Out,
                            N0, N1, N2,
                            d0, d1, d2,
                            input_dim,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N0 * N1 * N2
    mask = offs < total

    # Decompose the contiguous input linear index into per-dim coordinates.
    c0 = offs % N0
    c1 = (offs // N0) % N1
    c2 = offs // (N0 * N1)

    # Hardswish: x * relu6(x + 3) / 6, with x in [-3, 3].
    x = tl.load(X + offs, mask=mask)
    x = tl.maximum(x + 3.0, 0.0)
    x = tl.minimum(x, 6.0)
    y = x * x / 6.0

    # Output layout inserts two input_dim-sized dims around the stack axis.
    # d0/d1/d2 are the leading strides of those two inserted dims; the
    # remaining input dims carry their own (contiguous) strides.
    if input_dim == 0:
        # out = (a, i, c1, c2)  -> a,i at d0,d1 ; c1,c2 contiguous
        out_off = c0 * d0 + c1 * d1 + c2 * d2
    elif input_dim == 1:
        # out = (c0, a, i, c2)  -> a,i at d1,d2 ; c0,c2 contiguous
        out_off = c0 * d0 + c1 * d1 + c2 * d2
    else:
        # out = (c0, c1, a, i)  -> a,i at d2,d3 ; c0,c1 contiguous
        out_off = c0 * d0 + c1 * d1 + c2 * d2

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

        out_shape = list(in_shape)
        out_shape.insert(stack_axis + 1, input_dim)
        out_shape.insert(stack_axis, input_dim)
        out_shape = tuple(out_shape)

        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        in_dims = [in_shape[0], in_shape[1], in_shape[2]]
        out_strides = out.stride()
        out_str = [out_strides[0], out_strides[1], out_strides[2]]

        in_numel = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(in_numel, BLOCK_SIZE),)
        _hardswish_stack_kernel[grid](
            x, out,
            in_dims[0], in_dims[1], in_dims[2],
            out_str[0], out_str[1], out_str[2],
            input_dim,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
