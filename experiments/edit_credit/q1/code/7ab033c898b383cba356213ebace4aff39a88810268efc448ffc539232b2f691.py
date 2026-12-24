import torch
import triton
import triton.language as tl


@triton.jit
def _ps_mean_v4(
    X_ptr, OUT_ptr,
    B, C, H, W,
    HW, H_out, W_out,
    R: tl.constexpr,
    R2: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Grid: (B * H,)
    # Each program handles one (b, h).
    # For each c in [0, C): load X[b, c*R2 : (c+1)*R2, h, 0:W] as contiguous (R2, W) block
    # Row i of that block has di=i//R, dj=i%R
    # Contributes to out[b, 0, h*R+di, w*R+dj]
    # Accumulate over c, divide by C, store.

    pid = tl.program_id(0)
    b = pid // H
    h = pid % H

    w_offs = tl.arange(0, BLOCK_W)
    w_mask = w_offs < W
    i_offs = tl.arange(0, R2)

    base = X_ptr + b * C * R2 * HW + h * W

    acc = tl.zeros((R2, BLOCK_W), dtype=X_ptr.dtype.element_ty)

    for c in range(0, C):
        offsets = i_offs[:, None] * HW + w_offs[None, :]
        load_mask = w_mask[None, :]
        tile = tl.load(base + c * R2 * HW + offsets, mask=load_mask, other=0.0)
        acc += tile

    acc = acc / C

    out_base = b * H_out * W_out + h * R * W_out
    di_vals = i_offs // R
    dj_vals = i_offs % R
    store_off = di_vals[:, None] * W_out + (w_offs[None, :] * R + dj_vals[:, None])
    store_mask = w_mask[None, :]

    tl.store(OUT_ptr + out_base + store_off, acc, mask=store_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = upscale_factor

    def forward(self, x):
        B, C_r2, H, W = x.shape
        r = self.r
        r2 = r * r
        C = C_r2 // r2
        H_out = H * r
        W_out = W * r
        HW = H * W

        out = torch.empty((B, 1, H_out, W_out), device=x.device, dtype=x.dtype)

        BLOCK_W = triton.next_power_of_2(W)

        grid = (B * H,)
        _ps_mean_v4[grid](
            x, out,
            B, C, H, W,
            HW, H_out, W_out,
            R=r,
            R2=r2,
            BLOCK_W=BLOCK_W,
        )
        return out
