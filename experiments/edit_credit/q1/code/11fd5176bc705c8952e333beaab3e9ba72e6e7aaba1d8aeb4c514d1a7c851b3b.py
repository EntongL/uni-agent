import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_sigmoid_kernel(x_ptr, out_ptr, N, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * K
    acc = tl.full((), float('inf'), dtype=tl.float32)
    for start in tl.range(0, K, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < K
        vals = tl.load(base + offs, mask=mask, other=float('inf'))
        acc = tl.minimum(acc, tl.min(vals))
    sig = 1.0 / (1.0 + tl.exp(-acc))
    tl.store(out_ptr + row, sig)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        N, K = x.shape
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(max(1, K))
        _min_sigmoid_kernel[(N,)](x, out, N, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
