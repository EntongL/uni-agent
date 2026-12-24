import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_sigmoid_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    m = tl.full((), float("inf"), dtype=tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        x = tl.load(base + offs)
        m = tl.minimum(m, tl.min(x, 0))
    sig = 1.0 / (1.0 + tl.exp(-m))
    tl.store(Out + row, sig)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[1]
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        _min_sigmoid_kernel[(x.shape[0],)](x, out, N, BLOCK_SIZE=N)
        return out
