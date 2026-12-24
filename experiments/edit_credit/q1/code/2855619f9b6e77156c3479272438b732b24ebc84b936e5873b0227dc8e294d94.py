import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_hardswish_kernel(x_ptr, out_ptr, N, C, K):
    # Each program handles one (batch, spatial) position.
    # x shape: (N, C, H, W) -> position index p over N*H*W, channel dim C.
    # For a given position, x is laid out as C channels each of size H*W.
    # Actually x is (N, C, H, W). For fixed (n, h, w), the C values are at
    # x[n, c, h, w] for c in [0, C). Stride between channels is H*W.
    # We compute topk over the C channel values for this position.
    pos = tl.program_id(0)
    # pos indexes over N * H * W. Decompose: n = pos // (H*W), hw = pos % (H*W)
    # But we don't have H,W separately; we know C and total size.
    # x is contiguous (N, C, H, W). For position (n, hw), channel c value is at
    # offset n*C*HW + c*HW + hw. So stride between channels = HW.
    # We need HW. total elements = N*C*HW. We can pass HW as a param.
    # Let's just load all C values for this position.
    # c in [0, C): offset = pos_base + c * HW where pos_base = n * C * HW + hw
    # pos = n * HW + hw  =>  n = pos // HW, hw = pos % HW
    # pos_base = n * C * HW + hw = (pos // HW) * C * HW + (pos % HW)
    HW = tl.num_programs(0) // N  # not reliable; pass as arg instead
    # Instead, pass HW explicitly.
    # For now, compute using the fact that we pass HW.
    # Reload: we'll pass HW as a kernel argument.
    pass


@triton.jit
def _topk_hardswish_kernel_impl(x_ptr, out_ptr, N, C, HW, K):
    pos = tl.program_id(0)
    n = pos // HW
    hw = pos % HW
    base = n * C * HW + hw
    # Load all C channel values for this position
    c_idx = tl.arange(0, C)
    vals = tl.load(x_ptr + base + c_idx * HW)
    # Find top-K values (and we just need the max of those top-K, which is the overall max)
    # Actually topk returns K largest, then gather gives those K values, then hardswish.
    # The output shape is (N, K, H, W) - wait, let's check.
    # torch.topk(x, k=K, dim=1) on (N, C, H, W) gives (N, K, H, W)
    # gather(x, 1, indices) gives (N, K, H, W)
    # So output is (N, K, H, W), where for each position we have K values.
    # We need to find the K largest values among C channels.
    # Since C=64 and K=3, we can do a simple selection.
    # For each of the K positions, find the max of remaining.
    # Simple approach: iterate K times, each time find max and mask it out.
    result = tl.zeros((K,), dtype=vals.dtype)
    masked = vals.clone()
    for k in tl.range(0, K):
        mx = tl.max(masked)
        result = tl.where(tl.arange(0, K) == k, mx, result)
        # Mask out the max (only one instance to avoid issues with duplicates)
        # Find index of first max
        max_idx = tl.argmax(masked, axis=0)
        masked = tl.where(c_idx == max_idx, float('-inf'), masked)
    # Hardswish: x * relu6(x + 3) / 6
    hs = result * tl.maximum(tl.maximum(result + 3, 0), 6) / 6
    # Store: output shape (N, K, H, W), position (n, k, hw)
    # offset = n * K * HW + k * HW + hw
    out_base = n * K * HW + hw
    k_idx = tl.arange(0, K)
    tl.store(out_ptr + out_base + k_idx * HW, hs)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k
        self.num_channels = num_channels

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty((N, self.topk_k, H, W), device=x.device, dtype=x.dtype)
        grid = (N * HW,)
        _topk_hardswish_kernel_impl[(grid,)](x, out, N, C, HW, self.topk_k)
        return out
