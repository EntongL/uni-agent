import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_hardswish_kernel(
    x_ptr,
    out_ptr,
    C,          # num channels (dim 1)
    HW,         # H * W spatial size
    K,          # topk_k
    BLOCK_C: tl.constexpr,
):
    # One program per (batch, spatial) element.
    pid = tl.program_id(0)
    b = pid // HW
    hw = pid % HW

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    x = tl.load(x_ptr + b * C * HW + offs_c * HW + hw, mask=mask_c, other=float("-inf"))

    # Descending sort -> x_sorted[k] is the (k+1)-th largest channel value.
    x_sorted = tl.sort(x, descending=True)

    offs_k = tl.arange(0, K)
    vals = tl.gather(x_sorted, offs_k, axis=0)

    # Hardswish: x * relu6(x + 3) / 6
    hs = vals * tl.maximum(tl.minimum(vals + 3.0, 6.0), 0.0) / 6.0

    tl.store(out_ptr + b * K * HW + offs_k * HW + hw, hs)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.topk_k
        HW = H * W
        out = torch.empty((B, K, H, W), dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        grid = (B * HW,)
        _topk_hardswish_kernel[grid](x, out, C, HW, K, BLOCK_C=BLOCK_C)
        return out
