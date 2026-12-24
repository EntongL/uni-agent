import torch
import triton
import triton.language as tl


@triton.jit
def _pixelshuffle_mean_kernel(
    X_ptr, OUT_ptr,
    B, C, H, W, r,
    H_out, W_out,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    # Each program handles one (b, tile_of_hw_in_output_space)
    # Output shape: (B, 1, H_out, W_out) where H_out = H*r, W_out = W*r
    # For output[b, 0, oh, ow]:
    #   h = oh // r, di = oh % r
    #   w = ow // r, dj = ow % r
    #   chan_off = di * r + dj
    #   val = (1/C) * sum_{c=0}^{C-1} X[b, c*r*r + chan_off, h, w]

    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    # linear index in output spatial dims
    hw_start = pid_hw * BLOCK_HW
    hw_offsets = hw_start + tl.arange(0, BLOCK_HW)
    hw_mask = hw_offsets < (H_out * W_out)

    oh = hw_offsets // W_out
    ow = hw_offsets % W_out

    h = oh // r
    di = oh % r
    w = ow // r
    dj = ow % r
    chan_off = di * r + dj  # shape (BLOCK_HW,)

    # X shape: (B, C*r^2, H, W) contiguous
    # X[b, ch, h, w] flat offset: ((b * C * r * r + ch) * H + h) * W + w
    # For each hw element, we need to sum over c in [0, C):
    #   ch = c * r * r + chan_off[hw_elem]
    # We'll loop over c in blocks of BLOCK_C

    r2 = r * r
    HW = H * W

    # Base pointer for this b: X + b * (C * r2 * HW)
    x_base = X_ptr + pid_b * (C * r2 * HW)

    acc = tl.zeros((BLOCK_HW,), dtype=X_ptr.dtype.element_ty)

    c_offsets = tl.arange(0, BLOCK_C)
    for c_start in range(0, C, BLOCK_C):
        c_vals = c_start + c_offsets  # (BLOCK_C,)
        c_mask = c_vals < C  # (BLOCK_C,)

        # For each (c, hw_elem): ch = c * r2 + chan_off[hw_elem]
        # offset = (c * r2 + chan_off) * HW + h * W + w
        # We need a 2D tile: (BLOCK_C, BLOCK_HW)
        # chan_off is (BLOCK_HW,), c_vals is (BLOCK_C,)
        # ch_2d = c_vals[:, None] * r2 + chan_off[None, :]  # (BLOCK_C, BLOCK_HW)
        # h_2d = h[None, :]  # (1, BLOCK_HW) broadcast
        # w_2d = w[None, :]
        # spatial_off = h * W + w  # (BLOCK_HW,)
        spatial_off = h * W + w  # (BLOCK_HW,)

        ch_2d = c_vals[:, None] * r2 + chan_off[None, :]  # (BLOCK_C, BLOCK_HW)
        # flat offset within b: ch_2d * HW + spatial_off[None, :]
        offsets_2d = ch_2d * HW + spatial_off[None, :]  # (BLOCK_C, BLOCK_HW)

        mask_2d = c_mask[:, None] & hw_mask[None, :]  # (BLOCK_C, BLOCK_HW)

        vals = tl.load(x_base + offsets_2d, mask=mask_2d, other=0.0)  # (BLOCK_C, BLOCK_HW)
        acc += tl.sum(vals, axis=0)  # (BLOCK_HW,)

    acc = acc / C

    # Store to OUT: shape (B, 1, H_out, W_out), contiguous
    # OUT[b, 0, oh, ow] flat: (b * H_out + oh) * W_out + ow = b * H_out * W_out + hw_offsets
    out_offsets = pid_b * (H_out * W_out) + hw_offsets
    tl.store(OUT_ptr + out_offsets, acc, mask=hw_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = upscale_factor

    def forward(self, x):
        B, C_r2, H, W = x.shape
        r = self.r
        C = C_r2 // (r * r)
        H_out = H * r
        W_out = W * r

        out = torch.empty((B, 1, H_out, W_out), device=x.device, dtype=x.dtype)

        BLOCK_C = triton.next_power_of_2(C)
        # Choose BLOCK_HW to cover reasonable tiles
        total_hw = H_out * W_out
        BLOCK_HW = min(triton.next_power_of_2(W_out), 256)
        num_hw_tiles = triton.cdiv(total_hw, BLOCK_HW)

        grid = (B, num_hw_tiles)
        _pixelshuffle_mean_kernel[grid](
            x, out,
            B, C, H, W, r,
            H_out, W_out,
            BLOCK_C=BLOCK_C,
            BLOCK_HW=BLOCK_HW,
        )
        return out
