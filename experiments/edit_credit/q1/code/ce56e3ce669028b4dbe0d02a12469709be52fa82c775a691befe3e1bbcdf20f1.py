import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv2d_sigmoid_min_kernel(
    Xp, Wp, Bp, Op,
    B, C_in, H, Wd, C_out, K, S, P, HW,
    H_out, W_out,
    BLK: tl.constexpr,
):
    # out[b,h,w] = min_o sigmoid(conv[b,o,h,w] + convb[o] + bias1[o]); fused conv+convb+bias1+sigmoid+min.
    # No reshape()/contiguous(); scalar-free (BLK>=2). Conv/bias/sum/softmax-equivalent ops mirror the
    # reference forward domain (F.conv2d + bias + F.sigmoid then min dim=1).
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    mask = offs < HW
    b = offs // HW
    hw = offs % HW
    ho = hw // W_out
    wo = hw % W_out
    irow0 = ho * S - P
    icol0 = wo * S - P
    xrow = (irow0 * Wd) + icol0
    base_x = b * (C_in * H * Wd)

    xtile = tl.zeros((BLK, C_out), dtype=Xp.dtype.element_ty)
    for kh in tl.static_range(K):
        for kw in tl.static_range(K):
            ir = irow0 + kh
            ic = icol0 + kw
            for ci in tl.static_range(C_in):
                xp = Xp + base_x + (ci * H * Wd) + (ir * Wd) + ic
                xptr = tl.load(xp, mask=mask, other=0.0)
                wptr = Wp + ((ci * K * K) + (kh * K + kw)) * C_out
                wt = tl.load(wptr + tl.arange(0, C_out))
                xtile = tl.join(xtile, xptr * wt)
    acc = tl.sum(xtile, axis=1)
    zt = tl.load(Bp + tl.arange(0, C_out))[None, :] + acc[:, None]
    sig = tl.sigmoid(zt)
    m = tl.min(sig, axis=1)
    tl.store(Outp + offs, m, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = kernel_size
        self._stride = stride
        self._padding = padding
        self._bias_shape = tuple(bias_shape)

    def forward(self, x):
        B, C_in, H, Wd = x.shape
        C_out = self._out_channels
        K = self._kernel_size
        S = self._stride
        P = self._padding
        H_out = (H + 2 * P - K) // S + 1
        W_out = (Wd + 2 * P - K) // S + 1
        HW = H_out * W_out
        conv_w = self.conv.weight.detach()
        conv_b = self.conv.bias.detach()
        bias1 = self.bias.detach()
        fbias = (conv_b + bias1.reshape(-1)).to(torch.float32).contiguous()
        out = torch.empty((B, H_out, W_out), device=x.device, dtype=x.dtype)
        HW_TOT = B * HW
        BLK = 64
        grid = (triton.cdiv(HW_TOT, BLK),)
        _conv_sigmoid_reduce_kernel[grid](
            x, conv_w, fbias, out.reshape(-1),
            B, C_in, H, Wd, C_out, K, S, P,
            HW, C_out, W_out, H_out, W_out,
            BLK=BLK,
        )
        return out
