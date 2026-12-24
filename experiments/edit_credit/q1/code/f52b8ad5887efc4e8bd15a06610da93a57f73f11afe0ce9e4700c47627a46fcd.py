import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(
    in_ptr,
    out_ptr,
    n_elements,
    in_dim,
    BHW,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # Decompose flat output index into (k, d, inner)
    # out layout: (in_dim, in_dim, *in_shape), contiguous
    rem = offs
    inner = rem % BHW
    rem = rem // BHW
    d = rem % in_dim
    k = rem // in_dim

    # input layout: (*in_shape), contiguous
    x = tl.load(in_ptr + inner, mask=mask, other=0.0)

    # Hardswish: x * clamp(x + 3, 0, 6) / 6
    h = x * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0) / 6.0

    tl.store(out_ptr + offs, h, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        in_dim = self.input_dim
        in_shape = x.shape
        BHW = x.numel()
        n_elements = in_dim * in_dim * BHW
        out = torch.empty((in_dim, in_dim) + tuple(in_shape), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _hardswish_stack_kernel[grid](
            x, out, n_elements, in_dim, BHW, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
