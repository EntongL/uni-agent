import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(X, Out, M, N, CLAMP_VAL, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    x = tl.load(X + row * N + tl.arange(0, BLOCK_N))
    x = tl.minimum(tl.maximum(x, -CLAMP_VAL), CLAMP_VAL)
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    out = e / tl.sum(e, axis=0)
    tl.store(Out + row * N + tl.arange(0, BLOCK_N), out)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        grid = (M,)
        _clamp_softmax_kernel[grid](
            x, out, M, N, self.clamp_val, BLOCK_N=N
        )
        return out
