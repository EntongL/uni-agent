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
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    hw_start = pid_hw * BLOCK_HW
    hw_offsets = hw_start + tl.arange(0, BLOCK_HW)
    hw_mask = hw_offsets < (H_out * W_out)

    oh = hw_offsets // W_out
    ow = hw_offsets % W_out

    h = oh // r
    di = oh % r
    w = ow // r
    dj = ow % r
    chan_off = di * r + dj

    r2 = r * r
    HW = H * W

    x_base = X_ptr + pid_b * (C * r2 * HW)

    acc = tl.zeros((BLOCK_HW,), dtype=X_ptr.dtype.element_ty)

    c_offsets = tl.arange(0, BLOCK_C)
    for c_start in range(0, C, BLOCK_C):
        c_vals = c_start + c_offsets
        c_mask = c_vals < C

        spatial_off = h * W + w
        ch_2d = c_vals[:, None] * r2 + chan_off[None, :]
        offsets_2d = ch_2d * HW + spatial_off[None, :]
        mask_2d = c_mask[:, None] & hw_mask[None, :]

        vals = tl.load(x_base + offsets_2d, mask=mask_2d, other=0.0)
        acc += tl.sum(vals, axis=0)

    acc = acc / C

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
        total_hw = H_out * W_out
        BLOCK_HW = 64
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
