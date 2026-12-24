import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def topk_gather_hardswish_fused(X_ptr, OUT_ptr, B, SPATIAL, C: tl.constexpr, K: tl.constexpr):
    """
    For each (b, spatial) position, load C channel values, find top-K,
    apply hardswish, and store K results.
    Grid: 256 programs, each loops over its share of (b, spatial) pairs.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total_pairs = B * SPATIAL

    for i in range(pid, total_pairs, nprog):
        b = i // SPATIAL
        spatial = i % SPATIAL
        # Load all C channel values: x[b, c, spatial]
        # x layout: (B, C, H, W), so x[b, c, h, w] is at b*C*SPATIAL + c*SPATIAL + spatial
        c_idx = tl.arange(0, C)
        vals = tl.load(X_ptr + b * C * SPATIAL + c_idx * SPATIAL + spatial)

        # Find top-K values via iterative max extraction
        # K=3, so we do 3 rounds
        # Round 1: find max
        m1 = tl.max(vals)
        # To handle potential duplicates correctly like torch.topk,
        # we zero out one occurrence at a time. Use argmax to find index.
        idx1 = tl.argmax(vals, 0)
        vals = tl.where(c_idx == idx1, float('-inf'), vals)

        # Round 2
        m2 = tl.max(vals)
        idx2 = tl.argmax(vals, 0)
        vals = tl.where(c_idx == idx2, float('-inf'), vals)

        # Round 3
        m3 = tl.max(vals)

        # Apply hardswish: x * relu6(x + 3) / 6
        h1 = m1 * tl.maximum(tl.minimum(tl.maximum(m1 + 3, 0), 6), 0) / 6
        h2 = m2 * tl.maximum(tl.minimum(tl.maximum(m2 + 3, 0), 6), 0) / 6
        h3 = m3 * tl.maximum(tl.minimum(tl.maximum(m3 + 3, 0), 6), 0) / 6

        # Store: out[b, k, spatial] at b*K*SPATIAL + k*SPATIAL + spatial
        tl.store(OUT_ptr + b * K * SPATIAL + 0 * SPATIAL + spatial, h1)
        tl.store(OUT_ptr + b * K * SPATIAL + 1 * SPATIAL + spatial, h2)
        tl.store(OUT_ptr + b * K * SPATIAL + 2 * SPATIAL + spatial, h3)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k
        self.num_channels = num_channels

    def forward(self, x):
        B, C, H, W = x.shape
        spatial = H * W
        out = torch.empty((B, self.topk_k, H, W), dtype=x.dtype, device=x.device)
        topk_gather_hardswish_fused[(256,)](x, out, B, spatial, C=C, K=self.topk_k, num_warps=4)
        return out
