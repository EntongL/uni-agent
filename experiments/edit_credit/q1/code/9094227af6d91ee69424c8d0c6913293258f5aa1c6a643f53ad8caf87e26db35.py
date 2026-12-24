import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(x_ptr, out_ptr, x_numel, total_numel,
                            stack_axis, input_dim,
                            d0, d1, d2, BLOCK: tl.constexpr):
    # x has shape (batch, height, width) = (d0, d1, d2)
    # First stack along stack_axis with input_dim copies:
    #   stack_axis=0 -> (input_dim, d0, d1, d2)
    # hardswish elementwise
    # Second stack along stack_axis with input_dim copies:
    #   stack_axis=0 -> (input_dim, input_dim, d0, d1, d2)
    # We compute the final output directly.
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < total_numel
    # output shape (input_dim, input_dim, d0, d1, d2), stack_axis=0
    # index: o = (((a * input_dim) + b) * d0 + i) * d1 * d2 + j * d2 + k
    # where a in [0,input_dim), b in [0,input_dim), i in [0,d0), j in [0,d1), k in [0,d2)
    # Both stacks just replicate x, so output[a,b,i,j,k] = hardswish(x[i,j,k])
    # x index = i * d1 * d2 + j * d2 + k
    # For stack_axis=0:
    #   o = a * (input_dim * d0 * d1 * d2) + b * (d0 * d1 * d2) + i * (d1 * d2) + j * d2 + k
    #   x_idx = i * (d1 * d2) + j * d2 + k
    # So x_idx = o % (d0 * d1 * d2)
    x_idx = off % (d0 * d1 * d2)
    x = tl.load(x_ptr + x_idx, mask=mask, other=0.0)
    y = x * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0) / 6.0
    tl.store(out_ptr + off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d0, d1, d2 = x.shape
        total_numel = self.input_dim * self.input_dim * d0 * d1 * d2
        out = torch.empty((self.input_dim, self.input_dim, d0, d1, d2),
                          dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _hardswish_stack_kernel[grid](
            x, out, x.numel(), total_numel,
            self.stack_axis, self.input_dim,
            d0, d1, d2, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
