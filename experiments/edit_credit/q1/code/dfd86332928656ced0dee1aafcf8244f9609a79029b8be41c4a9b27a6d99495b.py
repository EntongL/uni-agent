import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_isinf_kernel(
    x_ptr,
    pooled_ptr,
    B, C, H, W,
    Hout, Wout,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # MaxPool2d kernel 2x2, stride 2, pad 0, then isinf -> float(0/1).
    # pooled has shape (B, C, Hout, Wout).
    pid = tl.program_id(0)
    c = tl.program_id(1)
    b = pid // (Hout * Wout // (BLOCK_H * BLOCK_W))
    rem = pid % (Hout * Wout // (BLOCK_H * BLOCK_W))
    ph = rem // (Wout // BLOCK_W)
    pw = rem % (Wout // BLOCK_W)

    phs = ph * BLOCK_H + tl.arange(0, BLOCK_H)
    pws = pw * BLOCK_W + tl.arange(0, BLOCK_W)

    h0 = phs * 2
    w0 = pws * 2

    mask_ph = phs < Hout
    mask_pw = pws < Wout

    h2 = h0[:, None, None, None] + tl.arange(0, 2)[None, None, :, None]
    w2 = w0[None, :, None, None] + tl.arange(0, 2)[None, None, None, :]

    x_base = x_ptr + b * C * H * W + c * H * W
    offs = h2 * W + w2
    xvals = tl.load(x_base + offs,
                    mask=mask_ph[:, None, None, None] & mask_pw[None, :, None, None],
                    other=0.0)
    m = tl.max(xvals, axis=2)
    m = tl.max(m, axis=2)
    inf = float("inf")
    isinf = (m == inf) | (m == -inf)
    out = isinf.to(tl.float32)

    po = phs[:, None] * Wout + pws[None, :]
    tl.store(pooled_ptr + b * C * Hout * Wout + c * Hout * Wout + po,
             out,
             mask=mask_ph[:, None] & mask_pw[None, :])


@triton.jit
def _conv2d_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    B, H, W, O,
    C: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_O: tl.constexpr,
    N_OBLOCK: tl.constexpr,
    N_HW: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_b = tl.program_id(1)

    pid_o = pid // N_HW
    rem = pid % N_HW
    pid_h = rem // (W // BLOCK_W)
    pid_w = rem % (W // BLOCK_W)

    hs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    ws = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    os = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)

    mask_h = hs < H
    mask_w = ws < W
    mask_o = os < O

    acc = tl.zeros((BLOCK_O, BLOCK_H, BLOCK_W), dtype=tl.float32)

    for c in tl.static_range(C):
        for kh in tl.static_range(3):
            for kw in tl.static_range(3):
                ih = hs + (kh - 1)
                iw = ws + (kw - 1)
                m = (mask_h & (ih >= 0) & (ih < H))[:, None] & \
                    (mask_w & (iw >= 0) & (iw < W))[None, :]
                x_base = x_ptr + pid_b * C * H * W + c * H * W
                xv = tl.load(x_base + ih[:, None] * W + iw[None, :], mask=m, other=0.0)
                w_base = w_ptr + c * 9 + kh * 3 + kw
                wv = tl.load(w_base + os, mask=mask_o, other=0.0)
                acc += xv[None, :, :] * wv[:, None, None]

    bv = tl.load(b_ptr + os, mask=mask_o, other=0.0)
    acc += bv[:, None, None]

    out_base = out_ptr + pid_b * O * H * W
    oo = os[:, None, None] * H * W + hs[None, :, None] * W + ws[None, None, :]
    tl.store(out_base + oo, acc,
             mask=mask_o[:, None, None] & mask_h[None, :, None] & mask_w[None, None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, max_pool_kernel_size, max_pool_stride, max_pool_padding, out_channels):
        super().__init__()
        self.max_pool = nn.MaxPool2d(kernel_size=max_pool_kernel_size, stride=max_pool_stride, padding=max_pool_padding)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x):
        B, C, H, W = x.shape
        Hout = H // 2
        Wout = W // 2
        O = self.out_channels

        pooled = torch.empty((B, C, Hout, Wout), device=x.device, dtype=torch.float32)

        BLOCK_H = 8
        BLOCK_W = 8
        grid0 = (B * (Hout // BLOCK_H) * (Wout // BLOCK_W), C)
        _maxpool2d_isinf_kernel[grid0](
            x, pooled, B, C, H, W, Hout, Wout,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, num_warps=4,
        )

        w = self.conv.weight
        b = self.conv.bias

        out = torch.empty((B, O, Hout, Wout), device=x.device, dtype=torch.float32)
        BH = 16
        BW = 16
        BO = 16
        n_hw = (Hout // BH) * (Wout // BW)
        n_oblock = O // BO
        grid = (n_oblock * n_hw, B)
        _conv2d_kernel[grid](
            pooled, w, b, out, B, Hout, Wout, O,
            C=C, BLOCK_H=BH, BLOCK_W=BW, BLOCK_O=BO,
            N_OBLOCK=n_oblock, N_HW=n_hw, num_warps=8,
        )
        return out
