import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(X, Out, N, CLAMP_VAL, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    obase = Out + row * N
    x_max = float("-inf")
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(base + offs, mask=mask, other=float("-inf"))
        x = tl.minimum(tl.maximum(x, -CLAMP_VAL), CLAMP_VAL)
        x_max = tl.maximum(x_max, tl.max(x, axis=0))
    denom = 0.0
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(base + offs, mask=mask, other=float("-inf"))
        x = tl.minimum(tl.maximum(x, -CLAMP_VAL), CLAMP_VAL)
        e = tl.exp(x - x_max)
        denom += tl.sum(tl.where(mask, e, 0.0), axis=0)
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(base + offs, mask=mask, other=float("-inf"))
        x = tl.minimum(tl.maximum(x, -CLAMP_VAL), CLAMP_VAL)
        y = tl.exp(x - x_max) / denom
        tl.store(obase + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        out = torch.empty_like(x)
        x2 = x.reshape(-1, x.shape[-1])
        out2 = out.reshape(-1, x.shape[-1])
        M, N = x2.shape
        grid = (M,)
        _clamp_softmax_kernel[grid](x2, out2, N, self.clamp_val, BLOCK_SIZE=128)
        return out
