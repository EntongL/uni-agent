import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv3d_triu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C_in, D_in, H_in, W_in,
    C_out, D_out, H_out, W_out,
    KD, KH, KW,
    SD, SH, SW,
    PD, PH, PW,
    DD, DH, DW,
    HAS_BIAS,
    TOTAL,
    BLOCK: tl.constexpr,
):
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for pid in range(pid0, TOTAL, num_progs):
        # Each iteration handles one (n, co, d, h)
        n = pid // (C_out * D_out * H_out)
        rem = pid % (C_out * D_out * H_out)
        co = rem // (D_out * H_out)
        rem2 = rem % (D_out * H_out)
        d = rem2 // H_out
        h = rem2 % H_out

        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        # accumulate over input channels and kernel taps
        for ci in range(C_in):
            for kd in range(KD):
                for kh in range(KH):
                    for kw in range(KW):
                        # input coords
                        id_ = d * SD - PD + kd * DD
                        ih = h * SH - PH + kh * DH
                        # bounds for id_, ih
                        if (id_ >= 0) & (id_ < D_in) & (ih >= 0) & (ih < H_in):
                            # weight tap scalar
                            wval = tl.load(w_ptr + (co * C_in + ci) * KD * KH * KW
                                           + kd * KH * KW + kh * KW + kw)
                            # input row: x[n, ci, id_, ih, w] for w in [0, W_out)
                            # valid w where iw = w*SW - PW + kw*DW in [0, W_in)
                            for w0 in range(0, W_out, BLOCK):
                                w_off = w0 + tl.arange(0, BLOCK)
                                w_mask = w_off < W_out
                                iw = w_off * SW - PW + kw * DW
                                in_mask = w_mask & (iw >= 0) & (iw < W_in)
                                xval = tl.load(
                                    x_ptr + ((n * C_in + ci) * D_in + id_) * H_in * W_in
                                    + ih * W_in + iw,
                                    mask=in_mask, other=0.0,
                                )
                                acc += xval * wval
        # add bias
        if HAS_BIAS:
            acc += tl.load(b_ptr + co)
        # store with triu: zero out where w < (d*H_out + h)  (row index in 2D matrix)
        row = d * H_out + h
        w_off = tl.arange(0, BLOCK)
        triu_mask = w_off >= row
        final_mask = (w_off < W_out) & triu_mask
        out_ptr_off = ((n * C_out + co) * D_out + d) * H_out * W_out + h * W_out + w_off
        tl.store(out_ptr + out_ptr_off, tl.where(final_mask, acc, 0.0), mask=(w_off < W_out))


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self.kd, self.kh, self.kw = kernel_size
        else:
            self.kd = self.kh = self.kw = kernel_size
        if isinstance(stride, (tuple, list)):
            self.sd, self.sh, self.sw = stride
        else:
            self.sd = self.sh = self.sw = stride
        if isinstance(padding, (tuple, list)):
            self.pd, self.ph, self.pw = padding
        else:
            self.pd = self.ph = self.pw = padding
        if isinstance(dilation, (tuple, list)):
            self.dd, self.dh, self.dw = dilation
        else:
            self.dd = self.dh = self.dw = dilation
        self.has_bias = bias
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, self.kd, self.kh, self.kw) * 0.05)
        if bias:
            self.bias_param = nn.Parameter(torch.zeros(out_channels))
        else:
            self.bias_param = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        N, C_in, D_in, H_in, W_in = x.shape
        C_out = self.out_channels
        D_out = (D_in + 2 * self.pd - self.dd * (self.kd - 1) - 1) // self.sd + 1
        H_out = (H_in + 2 * self.ph - self.dh * (self.kh - 1) - 1) // self.sh + 1
        W_out = (W_in + 2 * self.pw - self.dw * (self.kw - 1) - 1) // self.sw + 1
        out = torch.empty((N, C_out, D_out, H_out, W_out), device=x.device, dtype=torch.float32)
        total = N * C_out * D_out * H_out
        grid = (256,)
        _conv3d_triu_kernel[grid](
            x, self.weight, self.bias_param, out,
            N, C_in, D_in, H_in, W_in,
            C_out, D_out, H_out, W_out,
            self.kd, self.kh, self.kw,
            self.sd, self.sh, self.sw,
            self.pd, self.ph, self.pw,
            self.dd, self.dh, self.dw,
            self.has_bias,
            total,
            BLOCK=_next_pow2(W_out),
        )
        return out
