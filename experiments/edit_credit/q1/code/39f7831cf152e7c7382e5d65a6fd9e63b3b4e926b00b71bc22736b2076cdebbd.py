import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(X, Out, M, N, CLAMP_VAL, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float("-inf"))
    x = tl.minimum(tl.maximum(x, -CLAMP_VAL), CLAMP_VAL)
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    denom = tl.sum(e, axis=0)
    y = e / denom
    tl.store(Out + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        out = torch.empty_like(x)
        if x.dim() == 2:
            M, N = x.shape
            BLOCK_SIZE = triton.next_power_of_2(N)
            grid = (M,)
            _clamp_softmax_kernel[grid](x, out, M, N, self.clamp_val, BLOCK_SIZE=BLOCK_SIZE)
        else:
            out.copy_(torch.softmax(torch.clamp(x, min=-self.clamp_val, max=self.clamp_val), dim=self.softmax_dim))
        return out
