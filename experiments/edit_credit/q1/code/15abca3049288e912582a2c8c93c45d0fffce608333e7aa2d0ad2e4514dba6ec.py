import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_sigmoid_min_elem_kernel(
    x_ptr, w_ptr, cb_ptr, bias_ptr, out_ptr,
    C, H, W, OH, OW, OC, KH, KW,
    Hs, Ws, pad,
    C_KH_KW,
):
    """out[n,oh,ow] = sigmoid( min over oc of conv_out[n,oc,oh,ow] + cb[oc] + bias[oc] ).

    Exactly one output element per program; all math scalar (provably identical to
    the reference's per-(n,oc,oh,ow) scalar reduction, then sigmoid(min_oc)).
    The oc-loop bound is the scalar OC, so every program runs the same (uniform)
    scalar loop body; oc-dependent loads are scalar -> no lane divergence.
    """
    pid = tl.program_id(0)
    n = pid // (OH * OW)
    rem = pid % (OH * OW)
    oh = rem // OW
    ow = rem % OW

    ih0 = oh * Hs - pad
    iw0 = ow * Ws - pad

    m = float("inf")
    for oc in tl.range(0, OC):
        pre = 0.0
        for ci in tl.range(0, C):
            for kh in tl.range(0, KH):
                ih = ih0 + kh
                if (ih >= 0) and (ih < H):
                    for kw in tl.range(0, KW):
                        iw = iw0 + kw
                        if (iw >= 0) and (iw < W):
                            xv = tl.load(x_ptr + (n * C + ci) * (H * W) + ih * W + iw)
                            wv = tl.load(w_ptr + (oc * C + ci) * (KH * KW) + kh * KW + kw)
                            pre += xv * wv
        pre += tl.load(cb_ptr + oc) + tl.load(bias_ptr + oc)
        if pre < m:
            m = pre
    s = tl.sigmoid(m)
    tl.store(out_ptr + n * (OH * OW) + oh * OW + ow, s)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        OC = self.out_channels
        KH = KW = self.kernel_size
        Hs = Ws = self.stride
        pad = self.padding
        OH = (H + 2 * pad - KH) // Hs + 1
        OW = (W + 2 * pad - KW) // Ws + 1

        w = self.conv.weight.detach().contiguous()
        cb = self.conv.bias.detach().contiguous()
        bias1d = self.bias.detach().reshape(-1).contiguous()
        dt = x.dtype
        if w.dtype != dt:
            w = w.to(dt); cb = cb.to(dt); bias1d = bias1d.to(dt)

        out = torch.empty((N, OH, OW), device=x.device, dtype=dt)
        _conv2d_sigmoid_min_elem_kernel[(N * OH * OW,)](
            x, w, cb, bias1d, out,
            C, H, W, OH, OW, OC, KH, KW,
            Hs, Ws, pad, C * KH * KW,
        )
        return out
