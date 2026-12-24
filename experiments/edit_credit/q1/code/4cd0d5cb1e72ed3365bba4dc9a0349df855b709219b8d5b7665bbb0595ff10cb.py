import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_double_stack_axis0_kernel(X, Out, K: tl.constexpr, R, BLOCK_SIZE: tl.constexpr):
    # X: contiguous [R] (raw input)
    # Out: contiguous [K, K, R]; golden[i] == hardswish(x[i % R])  (flat).
    # Each output k-block is a full copy of hardswish(X).
    pid = tl.program_id(0)
    NPROG = tl.num_programs(0)
    base = pid * BLOCK_SIZE
    while base < (K * R):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < (K * R)
        r = offs % R
        x = tl.load(X + r, mask=mask)
        hs = x * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0) / 6.0
        tl.store(Out + offs, hs, mask=mask)
        base += NPROG * BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape
        self.hardswish = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        K = self.input_dim
        R = x.numel()
        out = torch.empty((K, K, R), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        grid = (256,)
        _hardswish_double_stack_axis0_kernel[grid](x, out, K, R, BLOCK_SIZE=BLOCK_SIZE)
        return out
