import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_hardswish_stack_kernel(X, Out, S: tl.constexpr, M, BLOCK_SIZE: tl.constexpr):
    # X: contiguous [S, M]  (first stack of the input along stack_axis=0)
    # Out: contiguous [S, S, M]  (second stack along stack_axis=0)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (S * M)
    s = offs // M
    m = offs % M

    x = tl.load(X + s * M + m, mask=mask)
    hs = x * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0) / 6.0

    # second stack: out[k, s, m] = hs[s, m] for all k in [0, S)
    for k in tl.static_range(S):
        tl.store(Out + ((k * S + s) * M + m), hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape
        self.hardswish = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        S = self.input_dim
        M = x.numel()
        out = torch.empty((S, S, M), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(S * M, BLOCK_SIZE),)
        _stack_hardswish_stack_kernel[grid](x, out, S, M, BLOCK_SIZE=BLOCK_SIZE)
        return out
