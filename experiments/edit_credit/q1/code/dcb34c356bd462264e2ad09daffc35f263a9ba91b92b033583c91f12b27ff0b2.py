import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixelshuffle_sum_kernel(
    x_ptr,
    out_ptr,
    H, W,
    r,
    r2,
    n_out_ch,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W

    h_off = h0 + tl.arange(0, BLOCK_H)
    w_off = w0 + tl.arange(0, BLOCK_W)

    h_mask = h_off < H * r
    w_mask = w_off < W * r
    mask2d = h_mask[:, None] & w_mask[None, :]

    # PixelShuffle(r) produces (B, C/r^2, H*r, W*r) with
    #   ps[b, c, h, w] = x[b, c*r^2 + (h%r)*r + (w%r), h//r, w//r]
    # then sum over the C/r^2 output channels:
    #   out[b, 0, h, w] = sum_{c=0}^{C/r^2-1} x[b, (h%r)*r + (w%r) + c*r^2, h//r, w//r]
    hq = h_off // r
    wq = w_off // r
    base_ch = (h_off % r) * r + (w_off % r)  # [BLOCK_H]

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)
    for c0 in range(0, n_out_ch, BLOCK_C):
        c_off = c0 + tl.arange(0, BLOCK_C)
        c_mask = c_off < n_out_ch
        ch = base_ch[:, None] + c_off[None, :] * r2  # [BLOCK_H, BLOCK_C]
        offs = (
            pid_b * (r2 * H * W)
            + ch[:, :, None] * (H * W)
            + hq[:, None, None] * W
            + wq[None, None, :]
        )
        m3 = mask2d[:, :, None] & c_mask[None, :, None]
        vals = tl.load(x_ptr + offs, mask=m3, other=0.0)
        acc += tl.sum(vals, axis=1)

    out_off = pid_b * (H * W) + h_off[:, None] * W + w_off[None, :]
    tl.store(out_ptr + out_off, acc, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.upscale_factor = upscale_factor

    def forward(self, x):
        B, C, H, W = x.shape
        r = self.upscale_factor
        r2 = r * r
        n_out_ch = C // r2
        out = torch.empty((B, 1, H * r, W * r), dtype=x.dtype, device=x.device)

        BLOCK_H = 16
        BLOCK_W = 16
        BLOCK_C = 16
        grid = (B, triton.cdiv(H * r, BLOCK_H), triton.cdiv(W * r, BLOCK_W))
        _pixelshuffle_sum_kernel[grid](
            x, out, H, W, r, r2, n_out_ch,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C,
        )
        return out
