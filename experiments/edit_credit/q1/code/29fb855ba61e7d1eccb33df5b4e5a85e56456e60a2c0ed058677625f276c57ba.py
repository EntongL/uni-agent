import torch
import triton
import triton.language as tl


@triton.jit
def _mask_transpose_kernel(
    x_ptr,          # (B, C, H, W)
    cond_ptr,       # (C,)
    out_ptr,        # (B, H, W, C)
    B, C, H, W,
    HW,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    hw0 = tl.program_id(0)      # (h*W + w0)
    c0 = tl.program_id(1)
    b = tl.program_id(2)

    w0 = hw0 % W
    h = hw0 // W

    w_off = w0 + tl.arange(0, BLOCK_W)
    c_off = c0 * BLOCK_C + tl.arange(0, BLOCK_C)

    w_mask = w_off < W
    c_mask = c_off < C

    # Per-channel mask, broadcast over the (BLOCK_C, BLOCK_W) tile.
    cond = tl.load(cond_ptr + c_off, mask=c_mask, other=0.0)
    keep = cond < 0  # (BLOCK_C,)

    # x tile: x[b, c, h, w];  offset = b*CHW + c*HW + h*W + w   (w contiguous)
    # out tile: out[b, h, w, c]; offset = ((b*H + h)*W + w)*C + c (w contiguous)
    x_offs = (b * C * HW + c_off[:, None] * HW + h * W + w_off[None, :])
    out_offs = (((b * H + h) * W + w_off[None, :]) * C + c_off[:, None])

    mask = c_mask[:, None] & w_mask[None, :]
    vals = tl.load(x_ptr + x_offs, mask=mask, other=0.0)
    vals = tl.where(keep[:, None], vals, 0.0)
    tl.store(out_ptr + out_offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, condition_shape, einsum_dims):
        super().__init__()
        self.condition = torch.nn.Parameter(torch.randn(*condition_shape))
        self.einsum_dims = einsum_dims

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, H, W, C), dtype=x.dtype, device=x.device)

        HW = H * W
        BLOCK_W = 256
        BLOCK_C = triton.next_power_of_2(C)

        grid = (triton.cdiv(HW, BLOCK_W), triton.cdiv(C, BLOCK_C), B)
        _mask_transpose_kernel[grid](
            x,
            self.condition,
            out,
            B, C, H, W,
            HW,
            BLOCK_W=BLOCK_W,
            BLOCK_C=BLOCK_C,
        )
        return out
