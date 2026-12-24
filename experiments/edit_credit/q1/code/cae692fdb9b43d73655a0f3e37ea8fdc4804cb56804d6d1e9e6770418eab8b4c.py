import torch
import triton
import triton.language as tl


@triton.jit
def _where_einsum_bchw_bhwc_kernel(
    x_ptr, cond_ptr, out_ptr,
    B, C, H, W,
    TILE_H: tl.constexpr,
    TILE_W: tl.constexpr,
    TILE_C: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    h_start = pid_h * TILE_H
    w_start = pid_w * TILE_W

    h_ids = h_start + tl.arange(0, TILE_H)
    w_ids = w_start + tl.arange(0, TILE_W)
    c_ids = tl.arange(0, TILE_C)

    # Masks for boundary
    h_mask = h_ids < H
    w_mask = w_ids < W
    c_mask = c_ids < C
    # 3D mask: (TILE_H, TILE_W, TILE_C)
    mask_3d = h_mask[:, None, None] & w_mask[None, :, None] & c_mask[None, None, :]

    # Load condition values: shape (TILE_C,)
    cond_ptrs = cond_ptr + c_ids
    cond_mask_1d = c_mask
    cond_vals = tl.load(cond_ptrs, mask=cond_mask_1d, other=0.0)
    # Condition: cond < 0 means keep x, else 0
    cond_keep = (cond_vals < 0)  # shape (TILE_C,)

    # Source x[b, c, h, w] -> address: b*C*H*W + c*H*W + h*W + w
    # We want to load a (TILE_H, TILE_W, TILE_C) block from x
    # x address for (h, w, c) = b*C*H*W + c*H*W + h*W + w
    x_base = x_ptr + pid_b * C * H * W
    # 3D pointers: (TILE_H, TILE_W, TILE_C)
    x_ptrs = x_base + c_ids[None, None, :] * (H * W) + h_ids[:, None, None] * W + w_ids[None, :, None]

    x_vals = tl.load(x_ptrs, mask=mask_3d, other=0.0)

    # Apply where: if cond_keep[c] then x else 0
    keep_3d = cond_keep[None, None, :]  # broadcast to (TILE_H, TILE_W, TILE_C)
    result = tl.where(keep_3d, x_vals, 0.0)

    # Output out[b, h, w, c] -> address: b*H*W*C + h*W*C + w*C + c
    out_base = out_ptr + pid_b * H * W * C
    out_ptrs = out_base + h_ids[:, None, None] * (W * C) + w_ids[None, :, None] * C + c_ids[None, None, :]

    tl.store(out_ptrs, result, mask=mask_3d)


class ModelNew(torch.nn.Module):
    def __init__(self, condition_shape, einsum_dims):
        super().__init__()
        self.condition = torch.nn.Parameter(torch.randn(*condition_shape))
        self.einsum_dims = einsum_dims

    def forward(self, x):
        B, C, H, W = x.shape
        # Next power of 2 for C
        TILE_C = triton.next_power_of_2(C)
        TILE_H = 16
        TILE_W = 64

        out = torch.empty((B, H, W, C), device=x.device, dtype=x.dtype)

        grid = (B, triton.cdiv(H, TILE_H), triton.cdiv(W, TILE_W))
        _where_einsum_bchw_bhwc_kernel[grid](
            x, self.condition, out,
            B, C, H, W,
            TILE_H=TILE_H,
            TILE_W=TILE_W,
            TILE_C=TILE_C,
        )
        return out
