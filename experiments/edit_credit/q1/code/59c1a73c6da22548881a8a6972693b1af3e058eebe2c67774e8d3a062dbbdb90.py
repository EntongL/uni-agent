import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_hardswish_kernel(X, M, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < N
    x = tl.load(X + block, mask=mask)
    m = tl.load(M)
    y = x * m
    hs = y * tl.minimum(tl.maximum(y + 3.0, 0.0), 6.0) / 6.0
    tl.store(Out + block, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier_value):
        super().__init__()
        self.multiplier = nn.Parameter(torch.tensor(multiplier_value, dtype=torch.float32))

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        X = x.contiguous()
        M = self.multiplier.reshape(1).contiguous()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mul_hardswish_kernel[grid](X, M, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
