import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_hardswish_kernel(x_ptr, out_ptr, N, HW, C: tl.constexpr, K: tl.constexpr):
    pos = tl.program_id(0)
    n = pos // HW
    hw = pos % HW
    base = n * C * HW + hw
    # Load all C channel values for this position
    c_idx = tl.arange(0, C)
    vals = tl.load(x_ptr + base + c_idx * HW)
    # Find top-K values by iterative max selection
    result = tl.zeros((K,), dtype=vals.dtype)
    masked = vals
    for k in tl.range(0, K):
        mx = tl.max(masked)
        result = tl.where(tl.arange(0, K) == k, mx, result)
        max_idx = tl.argmax(masked, axis=0)
        masked = tl.where(c_idx == max_idx, float('-inf'), masked)
    # Hardswish: x * relu6(x + 3) / 6
    hs = result * tl.maximum(tl.maximum(result + 3, 0), 6) / 6
    # Store: output shape (N, K, H, W), position (n, k, hw)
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
        _topk_hardswish_kernel[(grid,)](x, out, N, HW, C=C, K=self.topk_k)
        return out
