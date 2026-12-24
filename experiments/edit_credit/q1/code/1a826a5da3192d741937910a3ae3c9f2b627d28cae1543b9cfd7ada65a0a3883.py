import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv_sigmoid_reduce_kernel(
    x_ptr, w_ptr, fbias_ptr, o_ptr,
    B, C_in, H, Wd, C_out, H_out, W_out,
    HW, HWd,
    K, S, P,
    KC,
):
    """
    Reference semantics:
      y0 = F.conv2d(x, conv.weight, conv.bias)          # [B, C_out, H_out, W_out]
      y1 = y0 + self.bias                                # bias1 [C_out,1,1] -> broadcasts over [B,C_out,H_out,W_out]
      y2 = sigmoid(y1)
      out[b, h, w] = min over o of y2[b, o, h, w]
    So per spatial pos y=(h,w): out[b,y] = min_o sigmoid( convout[b,o,y] + fbias[o] )
    where fbias[o] = conv.bias[o] + bias1[o] (bias1[b,o,y] is constant over y for the fixed b).
    """
    pid = tl.program_id(0)
    y = pid % HW
    b = pid // HW
    ho = y // W_out
    wo = y % W_out
    irow0 = ho * S - P
    icol0 = wo * S - P

    # conv patch [C_in, K, K]
    ci = tl.arange(0, KC)
    kq = tl.arange(0, KC)
    kh = kq // K
    kw = kq % K
    ir = irow0 + kh
    ic = icol0 + kw
    spatial_ok = (ir >= 0) & (ir < H) & (ic >= 0) & (ic < Wd)
    ci_ok = ci < C_in
    mask2 = spatial_ok[:, None, None] & ci_ok[:, None, None]

    xb = b * (C_in * HWd)
    xflat = (ci * HWd + (ir * Wd + ic))[:, None, None]
    patch = tl.load(x_ptr + xb + xflat, mask=mask2, other=0.0)  # [KC, KC, KC]
    patch = tl.reshape(patch, (KC, KC * KC))                    # [ci, kk]

    wflat = tl.load(w_ptr + (ci * (K * K) + kq)[:, None] * C_out + tl.arange(0, C_out)[None, :])  # [kk, o]
    convout = tl.sum(tl.trans(patch) * wflat, 0)  # [o]

    fbias = tl.load(fbias_ptr + tl.arange(0, C_out))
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

        KC = triton.next_power_of_2(C_in)
        KCC = triton.next_power_of_2(K * K)
        grid = (B * HW,)
        _conv_sigmoid_reduce_kernel[grid](
            xd, conv_w, fbias, out,
            B, C_in, H, Wd, C_out, H_out, W_out,
            HW, HWd,
            K, S, P,
            KC,
        )
        return out.to(x.dtype)
