import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(
    x_ptr, out_ptr,
    N, H, W, K,
    BLOCK_N: tl.constexpr,
):
    batch = tl.program_id(0)
    hw = tl.program_id(1)

    base = x_ptr + (batch * N + 0) * H * W
    # channel dimension is N (dim=1), spatial is H*W
    # x layout: [batch, N, H, W]; for a fixed (batch, hw) we gather over N
    # index into x: ((batch * N + c) * H + hw)
    # stride between channels = H*W
    n_off = tl.arange(0, BLOCK_N)
    mask = n_off < N
    vals = tl.load(base + n_off * H * W, mask=mask, other=float('-inf'))

    # find top-K values (K is small, e.g. 3)
    # We need the max of the top-K gathered values, then hardswish.
    # Actually: topk gives indices of K largest; gather x at those indices;
    # then hardswish each. Output shape matches indices shape [batch, K, H, W].
    # So for each of the K positions, we need the k-th largest value.
    # Simpler: compute sorted-desc values for top K.
    # Since K is tiny, do iterative argmax.

    # out layout: [batch, K, H, W]; out index = ((batch * K + k) * H + hw)
    work = vals  # copy
    for k in tl.range(0, K):
        m = tl.max(work)
        # store k-th largest
        tl.store(out_ptr + (batch * K + k) * H * W + hw, m)
        # remove one occurrence of the max
        work = tl.where(work == m, float('-inf'), work)
        # only remove one: set the first max to -inf
        # above sets ALL maxes to -inf; for distinct values fine, but ties?
        # Use a safer removal: zero out one element at the argmax position.


@triton.jit
def _topk_gather_hardswish_kernel_v2(
    x_ptr, out_ptr,
    N, H, W, K,
    BLOCK_N: tl.constexpr,
):
    batch = tl.program_id(0)
    hw = tl.program_id(1)

    base = x_ptr + (batch * N) * H * W
    n_off = tl.arange(0, BLOCK_N)
    mask = n_off < N
    vals = tl.load(base + n_off * H * W, mask=mask, other=float('-inf'))

    # iterative: find max, record, then zero out that single element
    work = vals
    for k in tl.range(0, K):
        m = tl.max(work)
        # position of one max element
        is_max = (work == m)
        # pick the lowest index among maxes to remove exactly one
        # remove by setting that lane to -inf; use cumulative to pick first
        # Simplest: subtract a large value at the first max using argmax-like
        # Use: new_work = where(is_max & (n_off == first_max_idx), -inf, work)
        first_idx = tl.min(tl.where(is_max, n_off, BLOCK_N))
        work = tl.where(n_off == first_idx, float('-inf'), work)
        # hardswish(m)
        hs = m * tl.maximum(tl.minimum(m + 3.0, 6.0), 0.0) / 6.0
        tl.store(out_ptr + (batch * K + k) * H * W + hw, hs)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k

    def forward(self, x):
        x = x.contiguous()
        batch, N, H, W = x.shape
        out = torch.empty((batch, self.topk_k, H, W), device=x.device, dtype=x.dtype)
        BLOCK_N = 128
        grid = (batch, H * W)
        _topk_gather_hardswish_kernel_v2[grid](
            x, out, N, H, W, self.topk_k,
            BLOCK_N=BLOCK_N,
        )
        return out
