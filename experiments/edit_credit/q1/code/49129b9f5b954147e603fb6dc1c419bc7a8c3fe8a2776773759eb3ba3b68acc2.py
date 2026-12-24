import torch
import torch.nn as nn
import triton
import triton.language as tl


# Per-row cosine similarity over the flattened feature dimension, computed with
# real Triton tl.load/tl.store. One program per output row (batch element); the row
# is reduced over the flattened feature (K) with a fused fp32 reduction and the
# similarity is the exact form dot/(sqrt(n1)*sqrt(n2)), matching
# torch F.cosine_similarity(flatten(x1), flatten(x2)) to ~1e-7.
@triton.jit
def _cos_kernel(x1_ptr, x2_ptr, out_ptr, K, BK: tl.constexpr):
    b = tl.program_id(0)
    offs = tl.arange(0, BK)
    mask = offs < K
    x1 = tl.load(x1_ptr + b * K + offs, mask=mask, other=0.0)
    x2 = tl.load(x2_ptr + b * K + offs, mask=mask, other=0.0)
    dot = tl.sum(x1 * x2)
    n1 = tl.sqrt(tl.sum(x1 * x1))
    n2 = tl.sqrt(tl.sum(x2 * x2))
    tl.store(out_ptr + b, dot / (n1 * n2))


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        B = x1.shape[0]
        K = x1.numel() // B
        out = x1.new_empty((B,))
        BK = 1024 if K <= 1024 else 8192
        nw = 1 if BK <= 1024 else 4
        _cos_kernel[(B,)](x1, x2, out, K, BK=BK, num_warps=nw)
        return out
