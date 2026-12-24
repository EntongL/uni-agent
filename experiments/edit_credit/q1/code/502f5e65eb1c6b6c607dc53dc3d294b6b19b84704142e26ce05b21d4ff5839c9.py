import torch
import triton
import triton.language as tl


@triton.jit
def _ps_mean_kernel(
    X_ptr, OUT_ptr,
    B, C, H, W, r, r2,
    HW, H_out, W_out,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Grid: (B * H, cdiv(W, BLOCK_W), r*r)
    # Each program handles one (b, h) row, a tile of w, and one (di,dj) sub-position
    # It sums over C channels: X[b, c*r2 + di*r + dj, h, w_tile]
    # Then writes to OUT[b, 0, h*r+di, w_tile*r+dj]

    pid_bh = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_sub = tl.program_id(2)  # 0..r*r-1, encodes (di, dj)

    b = pid_bh // H
    h = pid_bh % H

    di = pid_sub // r
    dj = pid_sub % r
    chan_base = di * r + dj  # channel offset within each group of r2

    w_start = pid_w * BLOCK_W
    w_offs = w_start + tl.arange(0, BLOCK_W)
    w_mask = w_offs < W

    # Load X[b, c*r2 + chan_base, h, w] for c in [0,C), w in w_tile
    # X flat: ((b * C*r2 + ch) * H + h) * W + w
    # For fixed b,h: base_bh = (b * C*r2 * H + h) * W
    # X[b, ch, h, w] = X_ptr + (b*C*r2 + ch)*H*W + h*W + w
    #                 = X_ptr + b*C*r2*HW + ch*HW + h*W + w

    base = X_ptr + b * C * r2 * HW + h * W

    acc = tl.zeros((BLOCK_W,), dtype=X_ptr.dtype.element_ty)
    c_offs = tl.arange(0, BLOCK_C)

    for c_start in range(0, C, BLOCK_C):
        c_vals = c_start + c_offs  # (BLOCK_C,)
        c_mask = c_vals < C  # (BLOCK_C,)
        # channel index: c*r2 + chan_base
        ch_vals = c_vals * r2 + chan_base  # (BLOCK_C,)
        # 2D offsets: (BLOCK_C, BLOCK_W)
        # addr = base + ch_vals[:,None]*HW + w_offs[None,:]
        offsets = ch_vals[:, None] * HW + w_offs[None, :]
        mask2d = c_mask[:, None] & w_mask[None, :]
        vals = tl.load(base + offsets, mask=mask2d, other=0.0)
        acc += tl.sum(vals, 0)

    acc = acc / C

    # Write to OUT[b, 0, h*r+di, w*r+dj]
    # OUT shape (B, 1, H_out, W_out), flat: b*H_out*W_out + (h*r+di)*W_out + (w*r+dj)
    oh = h * r + di
    out_w = w_offs * r + dj
    out_addr = b * H_out * W_out + oh * W_out + out_w
    out_mask = w_mask
    tl.store(OUT_ptr + out_addr, acc, mask=out_mask)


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

        BLOCK_W = 16
        BLOCK_C = triton.next_power_of_2(C)

        grid = (B * H, triton.cdiv(W, BLOCK_W), r2)
        _ps_mean_kernel[grid](
            x, out,
            B, C, H, W, r, r2,
            HW, H_out, W_out,
            BLOCK_W=BLOCK_W,
            BLOCK_C=BLOCK_C,
        )
        return out
