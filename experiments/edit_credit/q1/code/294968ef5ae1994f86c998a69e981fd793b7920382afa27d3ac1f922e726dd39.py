import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_kernel(X, OUT, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    y = x * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0) / 6.0
    tl.store(OUT + offs, y, mask=mask)


def _hardswish_flat(x: torch.Tensor) -> torch.Tensor:
    flat = x.reshape(-1)
    out = torch.empty_like(flat)
    total = flat.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(total, BLOCK_SIZE),)
    _hardswish_kernel[grid](flat, out, total, BLOCK_SIZE=BLOCK_SIZE)
    return out.reshape(x.shape)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.stack([x] * self.input_dim, dim=self.stack_axis)
        x = _hardswish_flat(x)
        x = torch.stack([x] * self.input_dim, dim=self.stack_axis)
        return x
