import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(X, OUT, N,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = x * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0) / 6.0
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape
        self.hardswish = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1) stack input_dim copies along stack_axis -> S1
        s1 = torch.stack([x] * self.input_dim, dim=self.stack_axis)
        # 2) hardswish via Triton kernel
        y = torch.empty_like(s1)
        N = s1.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _hardswish_stack_kernel[grid](s1, y, N, BLOCK_SIZE=BLOCK_SIZE)
        # 3) stack input_dim copies along stack_axis -> S2
        s2 = torch.stack([y] * self.input_dim, dim=self.stack_axis)
        return s2
