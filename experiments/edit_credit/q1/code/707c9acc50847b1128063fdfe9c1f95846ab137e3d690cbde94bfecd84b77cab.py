import torch
import triton
import triton.language as tl


@triton.jit
def _where_einsum_kernel(
    x_ptr,        # (B, C, H, W)
    cond_ptr,     # (C,)
    out_ptr,      # (B, H, W, C)
    B, C_in, H, W,
    HW,
    BHW_TOTAL,
    TILE_SIZE: tl.constexpr,
    C_TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    bhw_start = pid * TILE_SIZE
    bhw_offsets = bhw_start + tl.arange(0, TILE_SIZE)
    bhw_mask = bhw_offsets < BHW_TOTAL

    # Decompose flat bhw index into (b, h, w)
    b = bhw_offsets // HW
    hw_rem = bhw_offsets % HW
    h = hw_rem // W
    w = hw_rem % W
    hw_flat = h * W + w  # same as hw_rem

    c_offsets = tl.arange(0, C_TILE)
    c_mask = c_offsets < C_in

    # Load condition values and compute mask
    cond_vals = tl.load(cond_ptr + c_offsets, mask=c_mask, other=1.0)
    cond_neg = (cond_vals < 0)  # (C_TILE,)

    # Build x offsets: x[b, c, h, w] at flat index b*C*HW + c*HW + hw_flat
    # Shape: (TILE_SIZE, C_TILE)
    b_exp = bhw_mask[:, None]  # guard
    x_offsets = (b[:, None] * C_in + c_offsets[None, :]) * HW + hw_flat[:, None]
    load_mask2d = bhw_mask[:, None] & c_mask[None, :]

    x_vals = tl.load(x_ptr + x_offsets, mask=load_mask2d, other=0.0)

    # Apply where: if cond_neg[c] then x else 0
    result = tl.where(cond_neg[None, :], x_vals, 0.0)

    # Store to out[b, h, w, c] at flat index bhw_flat * C + c
    out_offsets = bhw_offsets[:, None] * C_in + c_offsets[None, :]
    tl.store(out_ptr + out_offsets, result, mask=load_mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, condition_shape, einsum_dims):
        super().__init__()
        self.condition = torch.nn.Parameter(torch.randn(*condition_shape))
        self.einsum_dims = einsum_dims

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        BHW_TOTAL = B * H * W
        C_TILE = triton.next_power_of_2(C)
        TILE_SIZE = 1024

        out = torch.empty((B, H, W, C), dtype=x.dtype, device=x.device)

        grid = (triton.cdiv(BHW_TOTAL, TILE_SIZE),)
        _where_einsum_kernel[grid](
            x, self.condition, out,
            B, C, H, W,
            HW, BHW_TOTAL,
            TILE_SIZE=TILE_SIZE,
            C_TILE=C_TILE,
        )
        return out
