import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_kernel(X, OUT, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask).to(tl.float32)
    y = x * tl.clamp(x + 3.0, 0.0, 6.0) / 6.0
    tl.store(OUT + offs, y.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = torch.stack([x] * self.input_dim, dim=self.stack_axis)
        flat = s1.reshape(-1)
        out1 = torch.empty_like(flat)
        total = flat.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _hardswish_kernel[grid](flat, out1, total, BLOCK_SIZE=BLOCK_SIZE)
        s2 = torch.stack([out1.reshape(s1.shape)] * self.input_dim,
                         dim=self.stack_axis)
        return s2
