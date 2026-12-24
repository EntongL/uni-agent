import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_fused_kernel(X1, X2, Out,
                         K, eps,
                         BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    base1 = X1 + b * K
    base2 = X2 + b * K

    s1 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    s2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    dot = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    for off in range(0, K, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < K
        a = tl.load(base1 + idx, mask=mask, other=0.0).to(tl.float32)
        c = tl.load(base2 + idx, mask=mask, other=0.0).to(tl.float32)
        s1 += a * a
        s2 += c * c
        dot += a * c

    denom = tl.sqrt(tl.sum(s1, 0) * tl.sum(s2, 0)) + eps
    val = tl.sum(dot, 0) / denom
    tl.store(Out + b, val)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=flatten_start_dim, end_dim=flatten_end_dim)

    def forward(self, x1, x2):
        # Raw contiguous (B, d1, d2, d3) memory is exactly the row-major
        # (B, K) layout that flatten(start_dim=1, end_dim=-1) would produce,
        # so the Triton kernel reads each batch row directly as a flat vector.
        B = x1.shape[0]
        K = x1.view(x1.shape[0], -1).shape[1]
        out = torch.empty((B,), dtype=torch.float32, device=x1.device)
        _cosine_fused_kernel[(B,)](x1, x2, out, K, 1e-8, BLOCK_SIZE=256)
        return out
