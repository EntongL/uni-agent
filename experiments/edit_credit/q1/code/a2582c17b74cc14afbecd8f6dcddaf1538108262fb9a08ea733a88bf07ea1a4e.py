import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_nearest_kernel(X, OUT, B, C, H, W, sf,
                             BL: tl.constexpr, BW: tl.constexpr):
    # Primary path for this shape: sf==2, W==W2, so BL==sf, BW==W.
    # Fully in-bounds nearest-neighbor gather (width) + replicate (height) + negate.
    # 2D [BL,BW] gather; mask m2 == 1 over the whole tile (no dead lanes), so it is
    # an exact no-op gate. Load mask must equal pointer rank (rank-2), no other.
    pid_c = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_w = tl.program_id(2)

    b = pid_bh // H
    h = pid_bh % H

    ow0 = pid_w * BW
    l = tl.arange(0, BL)
    w = tl.arange(0, BW)

    ow = ow0 + w[None, :]            # [BL, BW]
    w_src = (ow0 + l[:, None]) // sf  # [BL, 1]

    m2 = (w_src < W) & (w < W)        # [BL, BW]; all-true when BW==W

    x_ptrs = X + b * (C * H * W) + pid_c * (H * W) + h * W + w_src + ow
    x = tl.load(x_ptrs, mask=m2)

    out_off = b * (C * H * W) + pid_c * (H * W) + (h * sf + l[:, None]) * W + w[None, :]
    tl.store(OUT + out_off, -x, mask=m2)


@triton.jit
def _upsample_fallback_kernel(X, OUTF, C, H, W, sf, H2, W2, BLOCK: tl.constexpr):
    # Generic per-output-element gather (1D mask/other, rank 1 == pointer rank).
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = C * H2 * W2
    m = offs < total
    w = offs % W2
    r = offs // W2
    c = r % C
    r2 = r // C
    h2 = r2 % H2
    b = r2 // H2
    ws = w // sf
    hs = h2 // sf
    base = b * (C * H * W) + c * (H * W)
    val = tl.load(X + base + hs * W + ws, mask=m, other=0.0)
    tl.store(OUTF + offs, -val, mask=m)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        B, C, H, W = x.shape
        sf = self.scale_factor
        H2 = H * sf
        W2 = W * sf
        out = torch.empty((B, C, H2, W2), dtype=x.dtype, device=x.device)

        if W2 == W:
            BL = triton.next_power_of_2(sf)
            BW = triton.next_power_of_2(W)
            grid = (C, B * H, W2 // BW)
            _upsample_nearest_kernel[grid](x, out, B, C, H, W, sf, BL=BL, BW=BW)
            return out

        out_flat = out.view(B, C, H2 * W2)
        _upsample_fallback_kernel[triton.cdiv(C * H2 * W2, 1024)](
            x, out_flat, C, H, W, sf, H2, W2, BLOCK=1024
        )
        return out
