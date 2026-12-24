import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convtranspose_kernel(
    X, W, B, OUT,
    IC, OC, H, Wd,
    KH, KW,
    stride_h, stride_w,
    pad_h, pad_w,
    out_pad_h, out_pad_w,
    OOH, OOW,
):
    # program 0 -> batch, program 1 -> output channel
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)

    base_x = X + pid_b * IC * H * Wd
    base_out = OUT + pid_b * OC * OOH * OOW + pid_oc * OOH * OOW

    for h in range(OOH):
        for w in range(OOW):
            acc = tl.zeros((KH, KW), dtype=X.dtype.element_ty)
            for ic in range(IC):
                # source position for this output cell
                sh = h * stride_h - pad_h
                sw = w * stride_w - pad_w
                for kh in range(KH):
                    for kw in range(KW):
                        xh = sh + kh
                        xw = sw + kw
                        m = (xh >= 0) & (xh < H) & (xw >= 0) & (xw < Wd)
                        woff = ((ic * OC + pid_oc) * KH + kh) * KW + kw
                        xv = tl.load(base_x + (ic * H + xh) * Wd + xw, mask=m, other=0.0)
                        wv = tl.load(W + woff, mask=m, other=0.0)
                        acc += xv * wv
            bv = tl.load(B + pid_oc)
            val = tl.sum(acc) + bv
            tl.store(base_out + h * OOW + w, val)


@triton.jit
def _relu_pool_kernel(
    A, OUT,
    OC, OH, OW,
):
    # program 0 -> batch, program 1 -> channel
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    PH = OH // 2
    PW = OW // 2
    base_a = A + pid_b * OC * OH * OW + pid_c * OH * OW
    base_o = OUT + pid_b * OC * PH * PW + pid_c * PH * PW
    for ph in range(PH):
        for pw in range(PW):
            h0 = ph * 2
            w0 = pw * 2
            v00 = tl.load(base_a + h0 * OW + w0)
            v01 = tl.load(base_a + h0 * OW + (w0 + 1))
            v10 = tl.load(base_a + (h0 + 1) * OW + w0)
            v11 = tl.load(base_a + (h0 + 1) * OW + (w0 + 1))
            m = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))
            r = tl.maximum(m, 0.0)
            tl.store(base_o + ph * PW + pw, r)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias = bias
        self.deconv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )

    def forward(self, x):
        N, C, H, Wd = x.shape
        OC = self.out_channels
        KH = self.kernel_size
        KW = self.kernel_size
        sh = self.stride
        sw = self.stride
        ph = self.padding
        pw = self.padding
        opad_h = self.output_padding
        opad_w = self.output_padding
        OOH = (H - 1) * sh - 2 * ph + KH + opad_h
        OOW = (Wd - 1) * sw - 2 * pw + KW + opad_w

        dev = x.device
        x = x.contiguous()
        w = self.deconv.weight.contiguous()
        b = self.deconv.bias.contiguous() if self.deconv.bias is not None else None

        deconv = torch.empty((N, OC, OOH, OOW), device=dev, dtype=x.dtype)
        _convtranspose_kernel[(N, OC)](
            x, w, b, deconv,
            C, OC, H, Wd,
            KH, KW,
            sh, sw,
            ph, pw,
            opad_h, opad_w,
            OOH, OOW,
        )

        PH = OOH // 2
        PW = OOW // 2
        out = torch.empty((N, OC, PH, PW), device=dev, dtype=x.dtype)
        _relu_pool_kernel[(N, OC)](
            deconv, out,
            OC, OOH, OOW,
        )
        return out
