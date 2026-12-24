import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_hardswish_kernel(x_ptr, out_ptr, C, K,
                            stride_b, stride_c,
                            BLOCK_C: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = x_ptr + b * stride_b + c * stride_c
    # load the full channel (C elements)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    vals = tl.load(base + offs, mask=mask, other=float('-inf'))
    # find top-K max values iteratively
    result = tl.zeros((), dtype=tl.float32)
    for k in tl.range(0, K):
        m = tl.max(vals)
        result += m
        # remove one occurrence of the max
        vals = tl.where(vals == m, float('-inf'), vals)
        # only decrement count for one element: use a mask on first match
    # Actually we need to remove only ONE occurrence per iteration.
    # Redo: track removed count.
    # Simpler: recompute properly below.
    out_ptr + b * C + c  # no-op to keep pointer referenced
    tl.store(out_ptr + b * C + c, result)


@triton.jit
def _topk_hardswish_kernel_v2(x_ptr, out_ptr, C, K,
                               stride_b, stride_c,
                               BLOCK_C: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = x_ptr + b * stride_b + c * stride_c
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    vals = tl.load(base + offs, mask=mask, other=float('-inf'))

    # We need sum of top-K values. Iteratively remove one max each time.
    # To remove only one occurrence, track how many times we've removed
    # at each position using a running count.
    # Approach: for each iteration, find max, then zero out the FIRST
    # element equal to max that hasn't been zeroed yet.
    # Use a "removed" mask.
    removed = tl.zeros([BLOCK_C], dtype=tl.int32)
    total = tl.zeros((), dtype=tl.float32)
    for k in tl.range(0, K):
        m = tl.max(vals)
        total += m
        # mark first unremoved element equal to m as removed
        is_match = (vals == m) & (removed == 0)
        # find index of first match
        # use cumulative sum to identify the first
        cum = tl.cumsum(is_match.to(tl.int32), 0)
        first = is_match & (cum == 1)
        removed = removed + first.to(tl.int32)
        vals = tl.where(first, float('-inf'), vals)

    # hardswish: x * relu6(x + 3) / 6
    result = total * tl.maximum(tl.minimum(total + 3, 6), 0) / 6
    tl.store(out_ptr + b * C + c, result)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty(B, C, device=x.device, dtype=torch.float32)
        # x is (B, C, H, W); each "channel" is x[b, c, :, :] flattened to H*W
        # But reference does topk on dim=1 of (B, C, H*W)? No:
        # reference: x is (16, 64, 10, 10), topk on dim=1 means over C=64 dim
        # Wait, let me re-read: torch.topk(x, k=self.topk_k, dim=1)
        # x shape (16, 64, 10, 10), dim=1 is the 64 channel dim
        # So for each (b, h, w) position, we topk over the 64 channels
        # Then gather from dim=1, then hardswish
        # Output shape: (16, 3, 10, 10)
        # Actually topk returns (..., k, ...) so output is (16, 3, 10, 10)
        # Then gather(x, 1, indices) gives (16, 3, 10, 10)
        # Hardswish applied elementwise
        # So output shape is (16, 3, 10, 10)

        # Let me reconsider: x is (B=16, C=64, H=10, W=10)
        # topk(x, k=3, dim=1) -> values (16, 3, 10, 10), indices (16, 3, 10, 10)
        # gather(x, 1, indices) -> (16, 3, 10, 10)
        # Hardswish -> (16, 3, 10, 10)

        # So for each (b, h, w), we need top-3 values across the 64 channels
        # Grid: (B*H*W,) programs, each handles one (b,h,w) position
        # Load 64 values, find top-3 sum... no, top-3 values individually
        # Then apply hardswish to each

        # Output is (B, K, H, W) = (16, 3, 10, 10)
        out = torch.empty(B, self.topk_k, H, W, device=x.device, dtype=torch.float32)

        grid = (B * H * W,)
        _topk_hardswish_elementwise_kernel[grid](
            x, out, C, self.topk_k, H, W,
            BLOCK_C=triton.next_power_of_2(C),
        )
        return out


@triton.jit
def _topk_hardswish_elementwise_kernel(x_ptr, out_ptr, C, K, H, W,
                                         BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    # pid maps to (b, h, w)
    # x is (B, C, H, W), stride: b->C*H*W, c->H*W, h->W, w->1
    bw = pid  # b * H * W + h * W + w
    b = bw // (H * W)
    hw = bw % (H * W)

    # Load C values for this (b, hw) position
    # x[b, c, hw] = x_ptr[b * C * H * W + c * H * W + hw]
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    vals = tl.load(x_ptr + b * C * H * W + offs * H * W + hw, mask=mask, other=float('-inf'))

    # Find top-K values and store them
    removed = tl.zeros([BLOCK_C], dtype=tl.int32)
    for k in tl.range(0, K):
        m = tl.max(vals)
        # hardswish
        result = m * tl.maximum(tl.minimum(m + 3, 6), 0) / 6
        # out shape (B, K, H, W): out[b, k, hw]
        tl.store(out_ptr + b * K * H * W + k * H * W + hw, result)
        # remove one occurrence
        is_match = (vals == m) & (removed == 0)
        cum = tl.cumsum(is_match.to(tl.int32), 0)
        first = is_match & (cum == 1)
        removed = removed + first.to(tl.int32)
        vals = tl.where(first, float('-inf'), vals)
