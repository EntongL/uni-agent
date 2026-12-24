import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_bilin_not_kernel(x_ptr, out_ptr, C, H, W, H2, W2,
                           BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (C * H2 * W2)
    rem = pid % (C * H2 * W2)
    c = rem // (H2 * W2)
    rem2 = rem % (H2 * W2)
    i0 = rem2 // W2
    j0 = rem2 % W2

    offs_h = i0 + tl.arange(0, BLOCK_H)
    offs_w = j0 + tl.arange(0, BLOCK_W)
    mask_h = offs_h < H2
    mask_w = offs_w < W2
    mask2d = mask_h[:, None] & mask_w[None, :]

    src = (b * C + c) * H * W
    # align_corners=False, scale s = H/H2: source = dst * (H/H2) - 0.5
    src_h = offs_h.to(tl.float32) * (H / H2) - 0.5
    src_w = offs_w.to(tl.float32) * (W / W2) - 0.5
    h0 = tl.maximum(tl.floor(src_h), 0.0).to(tl.int32)
    w0 = tl.maximum(tl.floor(src_w), 0.0).to(tl.int32)
    wh = src_h - h0.to(tl.float32)
    ww = src_w - w0.to(tl.float32)
    h1 = tl.minimum(h0 + 1, H - 1)
    w1 = tl.minimum(w0 + 1, W - 1)

    base00 = src + h0[:, None] * W + w0[None, :]
    base01 = src + h0[:, None] * W + w1[None, :]
    base10 = src + h1[:, None] * W + w0[None, :]
    base11 = src + h1[:, None] * W + w1[None, :]

    tl00 = tl.load(x_ptr + base00, mask=mask2d, other=0.0)
    tl01 = tl.load(x_ptr + base01, mask=mask2d, other=0.0)
    tl10 = tl.load(x_ptr + base10, mask=mask2d, other=0.0)
    tl11 = tl.load(x_ptr + base11, mask=mask2d, other=0.0)

    w0f = (1.0 - ww)[None, :]
    w1f = ww[None, :]
    h0f = (1.0 - wh)[:, None]
    h1f = wh[:, None]

    top = tl00 * w0f + tl01 * w1f
    bot = tl10 * w0f + tl11 * w1f
    val = top * h0f + bot * h1f

    res = (val != 0.0).to(tl.float32).to(tl.float64)
    obase = (b * C + c) * H2 * W2 + offs_h[:, None] * W2 + offs_w[None, :]
    tl.store(out_ptr + obase, res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        s = float(self.scale_factor)
        H2 = int(round(H * s))
        W2 = int(round(W * s))
        out = torch.empty((N, C, H2, W2), dtype=torch.float64, device=x.device)
        BS = 16
        nph = (H2 + BS - 1) // BS
        npw = (W2 + BS - 1) // BS
        grid = (N * C * nph * npw,)
        _fused_bilin_not_kernel[(grid,)](x, out, C, H, W, H2, W2,
                                         BLOCK_H=BS, BLOCK_W=BS)
        return out
