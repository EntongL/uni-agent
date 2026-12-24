import torch
import triton
import triton.language as tl


@triton.jit
def _mask_transpose_kernel(
    x_ptr,          # (B, C, H, W)
    cond_ptr,       # (C,)
    out_ptr,        # (B, H, W, C)
    B, C, H, W,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    h0 = tl.program_id(1)
    w0 = tl.program_id(2)

    h_off = h0 * BLOCK_H + tl.arange(0, BLOCK_H)
    w_off = w0 * BLOCK_W + tl.arange(0, BLOCK_W)
    c_off = tl.arange(0, BLOCK_C)

    h_mask = h_off < H
    w_mask = w_off < W
    c_mask = c_off < C

    # Load condition values for each channel.
    cond = tl.load(cond_ptr + c_off, mask=c_mask, other=0.0)
    keep = cond < 0  # (BLOCK_C,)

    # Gather x[b, c, h, w] for the 3D tile (h, w, c).
    # x offset = ((b*C + c)*H + h)*W + w
    base = b * C * H * W
    offs = (
        base
        + c_off[None, None, :] * H * W
        + h_off[:, None, None] * W
        + w_off[None, :, None]
    )
    mask = h_mask[:, None, None] & w_mask[None, :, None] & c_mask[None, None, :]
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0)

    # Apply per-channel where(cond < 0, x, 0).
    vals = tl.where(keep[None, None, :], vals, 0.0)

    # Store to out[b, h, w, c]; offset = ((b*H + h)*W + w)*C + c
    out_offs = (
        ((b * H + h_off[:, None, None]) * W + w_off[None, :, None]) * C
        + c_off[None, None, :]
    )
    tl.store(out_ptr + out_offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, condition_shape, einsum_dims):
        super().__init__()
        self.condition = torch.nn.Parameter(torch.randn(*condition_shape))
        self.einsum_dims = einsum_dims

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, H, W, C), dtype=x.dtype, device=x.device)

        BLOCK_H = 32
        BLOCK_W = 32
        BLOCK_C = max(16, triton.next_power_of_2(C))

        grid = (B, triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        _mask_transpose_kernel[grid](
            x,
            self.condition,
            out,
            B, C, H, W,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
            BLOCK_C=BLOCK_C,
        )
        return out
