import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


def _np2(n):
    r = 1
    while r < n:
        r <<= 1
    return r


@triton.jit
def _conv_sigmoid_reduce_kernel(
    x_ptr, w_ptr, fbias_ptr, o_ptr,
    B, C_in, H, Wd, C_out, H_out, W_out,
    HW, HWd,
    K, S, P,
    KC: tl.constexpr,
    KCC: tl.constexpr,
):
    """
    Reference semantics:
      y0 = F.conv2d(x, conv.weight, conv.bias)          # [B, C_out, H_out, W_out]
      y1 = y0 + self.bias                                # bias1 [C_out,1,1] -> broadcasts over [B,C_out,H_out,W_out]
      y2 = sigmoid(y1)
      out[b, h, w] = min over o of y2[b, o, h, w]
    Per spatial pos y=(h,w): out[b,y] = min_o sigmoid( convout[b,o,y] + fbias[o] )
    where fbias[o] = conv.bias[o] + bias1[o].
    """
    pid = tl.program_id(0)
    y = pid % HW
    b = pid // HW
    ho = y // W_out
    wo = y % W_out
    irow0 = ho * S - P
    icol0 = wo * S - P

    # conv patch [C_in, K, K]; KCC = next_pow2(K*K) rows padded over kk, KC = next_pow2(C_in)
    ci = tl.arange(0, KC)
    kk = tl.arange(0, KCC)
    kh = kk // K
    kw = kk % K
    ir = irow0 + kh
    ic = icol0 + kw
    spatial_ok = (ir >= 0) & (ir < H) & (ic >= 0) & (ic < Wd)
    kk_ok = kk < (K * K)
    ci_ok = ci < C_in
    mask2 = spatial_ok[None, :] & kk_ok[None, :] & ci_ok[:, None]

    xb = b * (C_in * HWd)
    # xflat[ci, kk] = ci*HWd + (ir*Wd+ic)   (kk -> kh,kw spatial)
    xflat = (ci * HWd)[:, None] + (ir * Wd + ic)[None, :]
    patch = tl.load(x_ptr + xb + xflat, mask=mask2, other=0.0)  # [KC, KCC]

    # wflat[kk, o] = W[ci? no: weight is [C_out, C_in, K, K]]
    # We need convout[o] = sum_{ci,kk} x[ci,kk] * W[o, ci, kk]
    o_idx = tl.arange(0, C_out)
    wbase = o_idx[None, None, :] * (C_in * K * K) + ci[None, :, None] * (K * K) + kk[:, None, None]
    wmask = kk_ok[:, None, None] & ci_ok[None, :, None]
    w3 = tl.load(w_ptr + wbase, mask=wmask, other=0.0)  # [KCC, KC, C_out]
    convout = tl.sum(patch[:, :, None] * w3, 0)  # [KC, C_out]
    convout = tl.sum(convout, 0)                 # [C_out]

    fbias = tl.load(fbias_ptr + o_idx)
    val = tl.sigmoid(convout + fbias)
    m = tl.min(val, 0)
    tl.store(o_ptr + b * HW + y, m)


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
        HWd = H * Wd

        conv_w = self.conv.weight.detach().to(torch.float32).contiguous()
        conv_b = self.conv.bias.detach()
        bias1 = self.bias.detach()
        fbias = (conv_b + bias1.reshape(-1)).to(torch.float32).contiguous()

        xd = x.to(torch.float32).contiguous()
        out = torch.empty((B, H_out, W_out), device=x.device, dtype=torch.float32)

        KC = _np2(C_in)
        KCC = _np2(K * K)
        grid = (B * HW,)
        _conv_sigmoid_reduce_kernel[grid](
            xd, conv_w, fbias, out,
            B, C_in, H, Wd, C_out, H_out, W_out,
            HW, HWd,
            K, S, P,
            KC=KC, KCC=KCC,
        )
        return out.to(x.dtype)
