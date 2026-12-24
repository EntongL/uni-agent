import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(
    X,
    OUT,
    K: tl.constexpr,
    HW,
    TILE: tl.constexpr,
):
    # One program per (batch, channel). X is 4D [B, C, H, W] contiguous.
    # The (H, W) plane for a given (b, c) is contiguous with stride 1.
    base = tl.program_id(0).to(tl.int64) * HW

    # Load the whole (H, W) plane for this (b, c), padded to TILE.
    offs = tl.arange(0, TILE)
    mask = offs < HW
    vals = tl.load(X + base + offs, mask=mask, other=float('-inf'))

    # Iteratively find top-K values (with their original positions).
    top_vals = tl.zeros((K,), dtype=vals.dtype)
    for k in tl.static_range(K):
        m = tl.max(vals, axis=0)
        idx = tl.argmax(vals, axis=0)
        top_vals = tl.where(tl.arange(0, K) == k, m, top_vals)
        # Remove the selected element so it is not picked again.
        vals = tl.where(tl.arange(0, TILE) == idx, float('-inf'), vals)

    # Hardswish: x * clamp(x + 3, 0, 6) / 6
    h = top_vals * tl.clamp(top_vals + 3.0, 0.0, 6.0) / 6.0

    out_offs = base + tl.arange(0, K)
    tl.store(OUT + out_offs, h)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        K = self.topk_k

        out = torch.empty((B, C, K), device=x.device, dtype=x.dtype)

        # TILE: constexpr power-of-two >= HW.
        TILE = triton.next_power_of_2(HW)

        # Grid: one program per (batch, channel) element.
        grid = (B * C,)
        _topk_gather_hardswish_kernel[grid](
            x, out,
            K=K,
            HW=HW,
            TILE=TILE,
        )
        return out
