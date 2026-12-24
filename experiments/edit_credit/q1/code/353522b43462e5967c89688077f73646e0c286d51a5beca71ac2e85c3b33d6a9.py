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
    # Use a large negative sentinel
    neg_inf = tl.minimum(tl.min(vals), -1e30)
    masked = vals
    # Store results in a K-sized vector
    k_idx = tl.arange(0, K)
    result = tl.zeros((K,), dtype=vals.dtype) + neg_inf
    for k in tl.range(0, K):
        mx = tl.max(masked)
        # Place mx at position k in result
        result = tl.where(k_idx == k, mx, result)
        # Mask out the element at the argmax position
        max_pos = tl.argmax(masked, axis=0)
        masked = tl.where(c_idx == max_pos, neg_inf, masked)
    # Hardswish: x * relu6(x + 3) / 6
    hs = result * tl.minimum(tl.maximum(result + 3, 0), 6) / 6
    # Store: output shape (N, K, H, W), position (n, k, hw)
    out_base = n * K * HW + hw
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
        _topk_hardswish_kernel[(N * HW, 1, 1)](x, out, N, HW, C=C, K=self.topk_k)
        return out
