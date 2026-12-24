import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(X, Out, N, clamp_val, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)
    x = tl.where(mask, x, float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    out = e / tl.sum(e, axis=0)
    tl.store(Out + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _clamp_softmax_kernel[grid](x, out, N, self.clamp_val, BLOCK_N=BLOCK_N)
        return out
