import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    isnan = tl.isnan(x)
    v = isnan.to(tl.float32)
    e = tl.exp(v)
    denom = tl.sum(e, axis=0)
    out = e / denom
    tl.store(OUT + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        N = self.in_features
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _isnan_softmax_kernel[(batch_size,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
