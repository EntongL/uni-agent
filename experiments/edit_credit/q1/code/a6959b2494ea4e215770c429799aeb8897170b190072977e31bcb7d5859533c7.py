import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(
    X,  # input tensor [B, C, H, W]
    OUT,  # output tensor [B, H, W]
    B, C, H, W,
    BLOCK_HW: tl.constexpr,
):
    pid = tl.program_id(0)
    n_hw = H * W

    # Each program handles a tile of HW elements
    hw_offsets = pid * BLOCK_HW + tl.arange(0, BLOCK_HW)
    hw_mask = hw_offsets < n_hw

    # hw_offsets maps to (h, w) where h = hw // W, w = hw % W
    h_idx = hw_offsets // W
    w_idx = hw_offsets % W

    # For each hw position, we need argmax over C dimension
    # X is [B, C, H, W], contiguous
    # X[b, c, h, w] is at offset b*C*H*W + c*H*W + h*W + w
    base_stride_c = H * W  # stride for c dimension
    base_stride_b = C * H * W  # stride for b dimension

    # We'll loop over B and C to find argmax
    # For a given (b, h, w), the values are X[b, c, h, w] for c in [0, C)
    # offset = b*base_stride_b + c*base_stride_c + h_idx*W + w_idx

    # We need to find argmax over c for each (b, h, w) in this tile
    # Since B is small (16) and C is small (3), we can loop over b
    # and for each b, load C values and find argmax

    # Process one b at a time would require B passes; instead, let's
    # have the grid be (B, HW/BLOCK_HW) and each program handles one b
    # Actually, let's restructure: grid = (B * ceil(HW/BLOCK_HW),)
    # pid_b = pid // (HW // BLOCK_HW + 1)  -- messy

    # Better approach: grid over B and HW tiles
    # Let's use 2D grid: (B, ceil(HW/BLOCK_HW))
    # But Triton uses program_id(0) for first dim. Let me use a flat approach.

    # Alternative: since C is small (3), load all C values for each hw in the tile
    # and compute argmax via comparison.
    # For a fixed b, we have C slices each of shape [H, W].
    # X[b, c, h, w] at offset b*C*H*W + c*H*W + (h*W + w)

    # Since C is a small runtime value, we'll use a loop over c.
    # But C could be up to some value. Let's use a constexpr-friendly approach.
    # Actually C is known at compile time if we pass it as constexpr, but it's a tensor dim.
    # Let's just loop over C with a while loop.

    # For simplicity and since C is small, let's process each b separately.
    # Grid: (B, num_hw_tiles)
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    hw_offsets2 = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
    hw_mask2 = hw_offsets2 < n_hw

    h_idx2 = hw_offsets2 // W
    w_idx2 = hw_offsets2 % W

    # For this b, find argmax over c
    # Initialize max_val and max_idx
    max_val = tl.full([BLOCK_HW], float('-inf'), dtype=X.dtype.element_ty)
    max_idx = tl.zeros([BLOCK_HW], dtype=tl.int32)

    # Loop over c
    for c in tl.range(0, C):
        # offset for X[b, c, h, w]
        offset = pid_b * base_stride_b + c * base_stride_c + hw_offsets2
        vals = tl.load(X + offset, mask=hw_mask2, other=float('-inf'))
        # Update max
        better = vals > max_val
        max_val = tl.where(better, vals, max_val)
        max_idx = tl.where(better, c, max_idx)

    # Now compute sinc(max_idx)
    # sinc(x) = sin(pi * x) / (pi * x) for x != 0, 1 for x == 0
    # max_idx is int32, need to convert to float
    max_idx_f = max_idx.to(tl.float32)
    pi_x = tl.math.pi * max_idx_f
    # sinc = sin(pi_x) / pi_x, with sinc(0) = 1
    sinc_val = tl.where(max_idx_f == 0.0, 1.0, tl.sin(pi_x) / pi_x)

    # Output shape is [B, H, W], contiguous
    # OUT[b, h, w] at offset b*H*W + h*W + w = b*n_hw + hw_offsets2
    out_offset = pid_b * n_hw + hw_offsets2
    tl.store(OUT + out_offset, sinc_val, mask=hw_mask2)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        n_hw = H * W

        out = torch.empty((B, H, W), dtype=x.dtype, device=x.device)

        BLOCK_HW = 128
        num_hw_tiles = triton.cdiv(n_hw, BLOCK_HW)

        grid = (B, num_hw_tiles)
        _argmax_sinc_kernel[grid](x, out, B, C, H, W, BLOCK_HW=BLOCK_HW)

        return out
