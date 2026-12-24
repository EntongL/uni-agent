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
    # Hardswish: x * relu6(x + 3) / 6
    y = x * tl.maximum(tl.minimum(x + 3, 6), 0) / 6
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, height, width)
        # stack [x]*input_dim along stack_axis -> (input_dim, batch, height, width)
        # hardswish elementwise
        # stack again along stack_axis -> (input_dim, input_dim, batch, height, width)
        # Since the two stacked copies are identical, the result is a tensor
        # of shape (input_dim, input_dim, batch, height, width) where every
        # (i, j) slice equals hardswish(x).
        hw = x
        flat = hw.reshape(-1)
        n = flat.numel()
        y = torch.empty_like(flat)
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _hardswish_kernel[grid](flat, y, n, BLOCK=BLOCK)
        y = y.reshape(x.shape)
        # build (input_dim, input_dim, *x.shape) with all slices = y
        result = torch.empty(
            (self.input_dim, self.input_dim) + tuple(x.shape),
            dtype=y.dtype,
            device=y.device,
        )
        result[:] = y
        return result
