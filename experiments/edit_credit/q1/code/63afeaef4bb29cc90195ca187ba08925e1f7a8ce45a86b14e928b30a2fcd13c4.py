import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(
    x_ptr, out_ptr,
    C, H, W,
    TOPK_K: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Each program handles one (batch, h, w) position
    spatial_idx = tl.program_id(0)
    hw = H * W
    b = spatial_idx // hw
    hw_idx = spatial_idx % hw
    h = hw_idx // W
    w = hw_idx % W

    # Load the C values for this (b, :, h, w)
    # x is (B, C, H, W), so x[b, c, h, w] is at b*C*H*W + c*H*W + h*W + w
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    vals = tl.load(x_ptr + (b * C + offs_c) * H * W + h * W + w,
                   mask=mask_c, other=float('-inf'))

    # Iteratively find the TOPK_K largest values
    result = tl.zeros((TOPK_K,), dtype=tl.float32)
    for k in tl.range(0, TOPK_K):
        m = tl.max(vals)
        max_idx = tl.argmax(vals, axis=0)
        result = tl.where(tl.arange(0, TOPK_K) == k, m, result)
        vals = tl.where(offs_c == max_idx, float('-inf'), vals)

    # Hardswish: x * relu6(x + 3) / 6
    hs = result * tl.minimum(tl.maximum(result + 3, 0), 6) / 6

    # out is (B, TOPK_K, H, W), so out[b, k, h, w] is at b*TOPK_K*H*W + k*H*W + h*W + w
    out_offs = tl.arange(0, TOPK_K)
    tl.store(out_ptr + (b * TOPK_K + out_offs) * H * W + h * W + w, hs)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k
        self.num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, self.topk_k, H, W), dtype=x.dtype, device=x.device)

        BLOCK_C = 1
        while BLOCK_C < C:
            BLOCK_C *= 2

        grid = (B * H * W,)
        _topk_gather_hardswish_kernel[grid](
            x, out,
            C, H, W,
            TOPK_K=self.topk_k,
            BLOCK_C=BLOCK_C,
        )
        return out
