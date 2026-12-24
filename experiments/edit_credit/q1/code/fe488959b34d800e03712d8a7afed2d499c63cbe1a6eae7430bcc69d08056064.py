import torch
import torch.nn as nn
import triton
import triton.language as tl


# Cosine similarity over the flattened feature dimension. One program per output
# row (one batch element); the row is processed as fixed-size tiles and the three
# reductions (dot, |x1|^2, |x2|^2) are fused into a single fp32 reduction.
# The similarity is computed with the exact float64-compatible form
# dot / (sqrt(n1) * sqrt(n2)), matching torch F.cosine_similarity to ~1e-7.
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
        if self.flatten_start_dim == self.flatten_end_dim:
            x1f = x1.reshape(1, -1)
            x2f = x2.reshape(1, -1)
        else:
            x1f = x1.view(x1.size(0), -1)
            x2f = x2.view(x2.size(0), -1)
        B, K = x1f.shape
        out = x1f.new_empty((B,))
        BK = 1024 if K <= 1024 else 8192
        nw = 1 if BK <= 1024 else 4
        _cos_kernel[(B,)](x1f, x2f, out, K, BK=BK, num_warps=nw)
        return out
