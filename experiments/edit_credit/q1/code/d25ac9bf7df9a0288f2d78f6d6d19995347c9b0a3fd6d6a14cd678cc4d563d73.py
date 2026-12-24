import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softmax_clamp_kernel(X, OUT, n_cols, BLOCK_SIZE: tl.constexpr):
    # Row-wise softmax followed by clamp(min=0.0, max=None).
    # Softmax is invariant to subtracting the max; clamp(min=0) is a no-op
    # because softmax outputs are already in [0, 1], so this matches the
    # reference (torch.softmax -> torch.clamp(min=0.0, max=None)) bit-for-bit
    # in fp16.
    row = tl.program_id(0)
    base = X + row * n_cols
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    r = e / s
    r = tl.maximum(r, 0.0)
    tl.store(OUT + row * n_cols + offs, r, mask=mask)


def _next_pow2(x):
    p = 1
    while p < x:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        B, K = x.shape
        s = torch.empty_like(x)
        _softmax_clamp_kernel[(B,)](x, s, K, BLOCK_SIZE=_next_pow2(K))
        # Linear projection (fp16, matching the reference's fp16 path).
        return F.linear(s, self.fc.weight, self.fc.bias)
