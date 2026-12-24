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
    HW, HWd, N,
    K, S, P,
    M32: tl.constexpr,
    CO: tl.constexpr,
):
    """
    Reference:
      y0 = F.conv2d(x, conv.weight, conv.bias)
      y1 = y0 + self.bias
      y2 = sigmoid(y1)
      out[b,h,w] = min_o y2[b,o,h,w]
    Per spatial pos y: out[b,y] = min_o sigmoid(convout[b,o,y] + fbias[o]), fbias[o]=convb[o]+bias1[o].
    convout[o] = sum_{ci,kk} x[ci,kk] * W[o,ci,kk]
    Single-stage fp32 reduction over flattened m = ci*(K*K)+kk to minimize rounding stages.
    """
    m = tl.arange(0, M32)
    o_idx = tl.arange(0, CO)
    KK = K * K
    ci = m // KK
    kk = m % KK
    kh = kk // K
    kw = kk % K
    m_ok = (m < (C_in * KK))
    ci_ok = ci < C_in
    o_ok = o_idx < C_out

    pid = tl.program_id(0)
    NP = tl.num_programs(0)
    for idx in range(pid, N, NP):
        y = idx % HW
        b = idx // HW
        ho = y // W_out
        wo = y % W_out
        irow0 = ho * S - P
        icol0 = wo * S - P
        ir = irow0 + kh
        ic = icol0 + kw
        spatial_ok = (ir >= 0) & (ir < H) & (ic >= 0) & (ic < Wd)
        mspatial = m_ok & spatial_ok & ci_ok

        xb = b * (C_in * HWd)
        xflat = (ci * HWd + (ir * Wd + ic))
        xv = tl.load(x_ptr + xb + xflat, mask=mspatial, other=0.0)  # [M32] fp32

        # wv[m, o] = W[o, ci, kk]
        woff = o_idx[None, :] * (C_in * KK) + (ci * KK + kk)[:, None]
        wmask = m_ok[:, None] & o_ok[None, :]
        wv = tl.load(w_ptr + woff, mask=wmask, other=0.0)  # [M32, CO] fp32

        prod = xv[:, None] * wv          # [M32, CO] fp32
        convout = tl.sum(prod, 0)        # [CO] single-stage fp32 sum
        z = convout + tl.load(fbias_ptr + o_idx, mask=o_ok, other=0.0)
        val = tl.sigmoid(z)
        mval = tl.min(val, 0)
        tl.store(o_ptr + idx, mval)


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
        N = B * HW

        conv_w = self.conv.weight.detach().to(torch.float32).contiguous()
        conv_b = self.conv.bias.detach()
        bias1 = self.bias.detach()
        fbias = (conv_b + bias1.reshape(-1)).to(torch.float32).contiguous()

        xd = x.to(torch.float32).contiguous()
        out = torch.empty((B, H_out, W_out), device=x.device, dtype=torch.float32)

        M32 = _np2(C_in * (K * K))
        CO = _np2(C_out)
        grid = (256,)
        _conv_sigmoid_reduce_kernel[grid](
            xd, conv_w, fbias, out,
            B, C_in, H, Wd, C_out, H_out, W_out,
            HW, HWd, N,
            K, S, P,
            M32=M32, CO=CO,
        )
        return out.to(x.dtype)
