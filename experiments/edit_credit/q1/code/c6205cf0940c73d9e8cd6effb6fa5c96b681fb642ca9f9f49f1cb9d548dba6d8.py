import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_sigmoid_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=float('inf'))
    m = tl.min(x, axis=0)
    sig = tl.sigmoid(m)
    tl.store(Out + row, sig)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[1]
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _min_sigmoid_kernel[(x.shape[0],)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
