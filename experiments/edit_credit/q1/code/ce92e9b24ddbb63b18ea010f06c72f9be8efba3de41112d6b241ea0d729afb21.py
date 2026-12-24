import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_kernel(X, Y, N, M, clip_value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N * M
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.minimum(tl.maximum(x, -clip_value), clip_value)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        M = x.shape[1]
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N * M, BLOCK_SIZE),)
        _clip_kernel[grid](x, out, N, M, float(self.clip_value), BLOCK_SIZE=BLOCK_SIZE)
        return out
