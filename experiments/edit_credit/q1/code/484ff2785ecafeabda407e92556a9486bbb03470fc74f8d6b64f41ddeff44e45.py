import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_eq_kernel(
    X, OUT,
    H, W, OH, OW, C,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_w = tl.program_id(2)

    n_h = tl.cdiv(OH, BLOCK_H)
    pid_c = pid_bc // n_h
    pid_h = pid_bc % n_h

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # align_corners=False: src = (dst + 0.5) * (S - 1) / (D - 1) - 0.5
    src_h = (offs_h + 0.5) * (H - 1) / (OH - 1) - 0.5
    src_w = (offs_w + 0.5) * (W - 1) / (OW - 1) - 0.5

    h0 = tl.floor(src_h).to(tl.int32)
    w0 = tl.floor(src_w).to(tl.int32)
    h1 = h0 + 1
    w1 = w0 + 1

    h0c = tl.maximum(tl.minimum(h0, H - 1), 0)
    h1c = tl.maximum(tl.minimum(h1, H - 1), 0)
    w0c = tl.maximum(tl.minimum(w0, W - 1), 0)
    w1c = tl.maximum(tl.minimum(w1, W - 1), 0)

    wh = src_h - h0
    ww = src_w - w0

    base = (pid_b * C + pid_c) * H * W
    # 2D index tiles: [BLOCK_H, 1] and [1, BLOCK_W] broadcast to [BLOCK_H, BLOCK_W]
    h0c2 = h0c[:, None]
    h1c2 = h1c[:, None]
    w0c2 = w0c[None, :]
    w1c2 = w1c[None, :]

    # X layout: [B, C, H, W] contiguous
    x00 = tl.load(X + base + h0c2 * W + w0c2)
    x01 = tl.load(X + base + h0c2 * W + w1c2)
    x10 = tl.load(X + base + h1c2 * W + w0c2)
    x11 = tl.load(X + base + h1c2 * W + w1c2)

    wh2 = wh[:, None]
    ww2 = ww[None, :]
    top = x00 * (1.0 - ww2) + x01 * ww2
    bot = x10 * (1.0 - ww2) + x11 * ww2
    val = top * (1.0 - wh2) + bot * wh2

    # torch.eq(x, x) -> x == x -> True for finite values
    eq = val == val

    out_off = (pid_b * C + pid_c) * OH * OW + offs_h[:, None] * OW + offs_w[None, :]
    tl.store(OUT + out_off, eq)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        B, C, H, W = x.shape
        sf = self.scale_factor
        OH = int(round(H * sf))
        OW = int(round(W * sf))
        out = torch.empty((B, C, OH, OW), dtype=torch.bool, device=x.device)

        BLOCK_H = 16
        BLOCK_W = 16
        n_h = triton.cdiv(OH, BLOCK_H)
        grid = (C * n_h, B, triton.cdiv(OW, BLOCK_W))
        _bilinear_eq_kernel[grid](
            x, out, H, W, OH, OW, C,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
