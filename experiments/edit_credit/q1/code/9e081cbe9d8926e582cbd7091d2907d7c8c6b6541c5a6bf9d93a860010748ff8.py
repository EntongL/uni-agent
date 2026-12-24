import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(
    X, OUT,
    B, C, H, W,
    K, D, P, S,
    oh, ow,
    L_total,
    BLOCK_OH: tl.constexpr,
    BLOCK_OW: tl.constexpr,
    BLOCK_C: tl.constexpr,
    KQ: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)

    c_off = tl.arange(0, BLOCK_C)
    k_off = tl.arange(0, KQ)
    tap_mask = k_off < K * K
    kr = k_off // K
    kw = k_off % K

    ohv = pid_oh * BLOCK_OH + tl.arange(0, BLOCK_OH)
    owv = pid_ow * BLOCK_OW + tl.arange(0, BLOCK_OW)

    oh_mask = ohv < oh
    ow_mask = owv < ow
    ohb = ohv[:, None, None]
    owb = owv[None, :, None]
    cb = c_off[None, None, :]
    kbb = k_off[None, None, :]
    krm = kr[None, None, :]
    kwm = kw[None, None, :]

    src_h = P + S * ohb + D * krm
    src_w = P + S * owb + D * kwm
    valid = (oh_mask[:, None, None]) & (ow_mask[None, :, None]) & (tap_mask[None, None, :])
    valid = valid & (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)

    xbase = pid_b.to(tl.int64) * (C * H * W)
    xoff = xbase + ((cb * H + src_h) * W + src_w)
    x = tl.load(X + xoff, mask=valid, other=0.0)
    x = tl.maximum(x, 0.0)  # relu

    l3d = (ohv[:, None, None] * ow + owv[None, :, None]).to(tl.int64)
    cb3 = (cb * KQ + kbb).to(tl.int64)
    obase = pid_b.to(tl.int64) * (C * KQ * L_total)
    outoff = obase + (cb3 * L_total + l3d)
    tl.store(OUT + outoff, x, mask=valid)


def _compute_oh_ow(H, W, K, D, P, S):
    kh = D * (K - 1) + 1
    khw = D * (K - 1) + 1
    oh = (H + 2 * P - kh + S - 1) // S + 1
    ow = (W + 2 * P - khw + S - 1) // S + 1
    return oh, ow


def _nprog_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        K = self.kernel_size
        D = self.dilation
        P = self.padding
        S = self.stride
        oh, ow = _compute_oh_ow(H, W, K, D, P, S)
        L_total = oh * ow
        KQ = _nprog_pow2(K * K)

        out = torch.empty((B, C * K * K, L_total), dtype=x.dtype, device=x.device)

        BLOCK_C = _nprog_pow2(C)
        BLOCK_OW = _nprog_pow2(ow)
        BLOCK_OH = _nprog_pow2(oh)

        grid = (B, oh // BLOCK_OH + 1, ow // BLOCK_OW + 1)

        _relu_unfold_kernel[grid](
            x, out,
            B, C, H, W,
            K, D, P, S,
            oh, ow,
            L_total,
            BLOCK_OH=BLOCK_OH,
            BLOCK_OW=BLOCK_OW,
            BLOCK_C=BLOCK_C,
            KQ=KQ,
        )
        return out
