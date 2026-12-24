import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(
    x_ptr, out_ptr,
    batch, num_channels, hw,
    K: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    # Each program handles one (batch, hw_tile)
    pid = tl.program_id(0)
    hw_per_batch = hw  # 100 for 10x10
    hw_tiles_per_batch = (hw + BLOCK_HW - 1) // BLOCK_HW
    b = pid // hw_tiles_per_batch
    hw_tile = pid % hw_tiles_per_batch

    hw_start = hw_tile * BLOCK_HW
    hw_end = tl.minimum(hw_start + BLOCK_HW, hw)

    # Load all channels for this batch and hw range
    # x shape: (batch, num_channels, hw)
    # We need to find top-K channels for each hw position

    # Load the full channel slice for this batch: (num_channels, BLOCK_HW)
    vals = tl.zeros((BLOCK_HW,), dtype=x_ptr.dtype.element_ty)

    # We'll do iterative top-K: find max, record, mask it out, repeat K times
    for k in tl.static_range(K):
        # Load all channels for the hw range
        # x[b, c, hw] for c in [0, num_channels)
        c_idx = tl.arange(0, BLOCK_HW)
        mask_hw = c_idx < hw_end - hw_start
        x_vals = tl.load(x_ptr + b * num_channels * hw + (hw_start + c_idx) + 0 * hw,
                          mask=mask_hw, other=float('-inf'))
        # x_vals is (BLOCK_HW,) — one hw position per lane, all channels loaded separately

        # Actually we need to load along the channel dim for each hw position
        # Let me restructure: for each hw position, load all 64 channels

        # Simpler approach: process one hw position at a time within the block
        # But that's serial. Let's use a 2D approach.

        # Load (num_channels, BLOCK_HW) tile
        # num_channels = 64, BLOCK_HW should be >= 100 for full hw
        # Let's use BLOCK_HW = 128 to cover 100 hw positions

        # For each hw position in the tile, find top-K among 64 channels
        # Load the full (num_channels, BLOCK_HW) block
        ch_idx = tl.arange(0, 64)
        hw_idx = tl.arange(0, BLOCK_HW)
        mask_2d = (hw_idx < hw_end - hw_start)
        tile = tl.load(x_ptr + b * num_channels * hw + ch_idx[:, None] * hw + (hw_start + hw_idx)[None, :],
                        mask=mask_2d[None, :], other=float('-inf'))
        # tile shape: (64, BLOCK_HW)

        # Find max along channel dim
        max_val = tl.max(tile, axis=0)
        max_ch = tl.argmax(tile, axis=0)

        # Apply hardswish: x * relu6(x + 3) / 6
        result = max_val * tl.minimum(tl.maximum(max_val + 3, 0), 6) / 6

        # Store to output: out[b, k, hw]
        out_hw = hw_start + hw_idx
        out_mask = out_hw < hw
        tl.store(out_ptr + b * K * hw + k * hw + out_hw, result, mask=out_mask)

        # Mask out the max channel for next iteration
        tile = tl.where(ch_idx[:, None] == max_ch[None, :], float('-inf'), tile)


@triton.jit
def _topk_gather_hardswish_kernel_v2(
    x_ptr, out_ptr,
    batch, num_channels, hw,
    K: tl.constexpr,
    NUM_CHANNELS: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    # Each program handles one (batch, hw_tile)
    pid = tl.program_id(0)
    hw_tiles_per_batch = (hw + BLOCK_HW - 1) // BLOCK_HW
    b = pid // hw_tiles_per_batch
    hw_tile = pid % hw_tiles_per_batch

    hw_start = hw_tile * BLOCK_HW
    hw_end = tl.minimum(hw_start + BLOCK_HW, hw)

    # Load (NUM_CHANNELS, BLOCK_HW) tile
    ch_idx = tl.arange(0, NUM_CHANNELS)
    hw_idx = tl.arange(0, BLOCK_HW)
    mask_2d = (hw_idx < hw_end - hw_start)
    tile = tl.load(x_ptr + b * NUM_CHANNELS * hw + ch_idx[:, None] * hw + (hw_start + hw_idx)[None, :],
                    mask=mask_2d[None, :], other=float('-inf'))
    # tile shape: (NUM_CHANNELS, BLOCK_HW)

    # Iteratively find top-K
    for k in tl.static_range(K):
        max_val = tl.max(tile, axis=0)
        # Apply hardswish: x * relu6(x + 3) / 6
        result = max_val * tl.minimum(tl.maximum(max_val + 3, 0), 6) / 6

        out_hw = hw_start + hw_idx
        out_mask = out_hw < hw
        tl.store(out_ptr + b * K * hw + k * hw + out_hw, result, mask=out_mask)

        # Find which channel had the max and mask it out
        max_ch = tl.argmax(tile, axis=0)
        tile = tl.where(ch_idx[:, None] == max_ch[None, :], float('-inf'), tile)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k
        self.num_channels = num_channels

    def forward(self, x):
        batch, channels, H, W = x.shape
        hw = H * W
        out = torch.empty((batch, self.topk_k, H, W), device=x.device, dtype=x.dtype)

        # Flatten spatial dims: x is (batch, channels, H, W) -> treat as (batch, channels, hw)
        # x is contiguous so x[b, c, h*W+w] works
        BLOCK_HW = 128  # covers 100 hw positions
        num_channels_pow2 = triton.next_power_of_2(self.num_channels)
        hw_tiles_per_batch = (hw + BLOCK_HW - 1) // BLOCK_HW
        grid = (batch * hw_tiles_per_batch,)

        _topk_gather_hardswish_kernel_v2[grid](
            x, out,
            batch, self.num_channels, hw,
            K=self.topk_k,
            NUM_CHANNELS=num_channels_pow2,
            BLOCK_HW=BLOCK_HW,
        )
        return out
