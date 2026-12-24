import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv3d_relu_bias_kernel(
    x_ptr, w_ptr, cb_ptr, b_ptr, out_ptr,
    C_in, D_in, H_in, W_in,
    C_out, KD, KH, KW,
    D_out, H_out, W_out,
    SD, SH, SW,           # spatial strides of input (in elements)
    PD, PH, PW,           # padding
    BH: tl.constexpr, BW: tl.constexpr,
):
    pid_od = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_n = tl.program_id(2)

    HW_in = H_in * W_in
    HW_out = H_out * W_out

    # output base for (n, oc, od) contiguous out[N, C_out, D_out, H_out, W_out]
    out_base = ((pid_n * C_out + pid_oc) * D_out + pid_od) * HW_out

    oh0 = tl.arange(0, BH)
    ow0 = tl.arange(0, BW)

    acc = tl.zeros((BH, BW), dtype=tl.float32)

    for kd in tl.range(0, KD):
        for kh in tl.range(0, KH):
            for kw in tl.range(0, KW):
                in_d = pid_od * SD + kd - PD
                dmask = (in_d >= 0) & (in_d < D_in)
                in_h_base = kh - PH
                in_w_base = kw - PW
                ih = oh0[:, None] * SH + in_h_base   # (BH,1)
                iw = ow0[None, :] * SW + in_w_base   # (1,BW)
                hmask = (ih >= 0) & (ih < H_in)
                wmask = (iw >= 0) & (iw < W_in)
                msp = hmask & wmask                  # (BH,BW)
                for ic in tl.range(0, C_in):
                    wt = tl.load(w_ptr + ((pid_oc * C_in + ic) * KD + kd) * KH * KW + kh * KW + kw)
                    m2d = msp & (dmask | (wt == 0))  # keep mask simple: use full dmask below
                    # proper mask includes depth validity
                    m2d = msp & dmask
                    addr = x_ptr + (pid_n * C_in + ic) * HW_in + in_d * HW_in + ih * W_in + iw
                    xv = tl.load(addr, mask=m2d, other=0.0)
                    acc += wt * xv

    cbv = tl.load(cb_ptr + pid_oc)
    acc += cbv
    acc = tl.maximum(acc, 0.0)
    bv = tl.load(b_ptr + pid_oc)
    acc += bv

    oh_full = oh0[:, None]
    ow_full = ow0[None, :]
    omask = (oh_full < H_out) & (ow_full < W_out)
    oaddr = out_ptr + out_base + oh_full * W_out + ow_full
    tl.store(oaddr, acc.to(out_ptr.dtype.element_ty), mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = tuple(kernel_size)
        self.stride = tuple(stride)
        self.padding = tuple(padding)
        self.bias_shape = tuple(bias_shape)

        self.conv3d = nn.Conv3d(in_channels, out_channels, self.kernel_size,
                                stride=self.stride, padding=self.padding, bias=True)
        self.relu = nn.ReLU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C_in, D_in, H_in, W_in = x.shape
        C_out = self.out_channels
        KD, KH, KW = self.kernel_size
        SD, SH, SW = self.stride
        PD, PH, PW = self.padding

        D_out = (D_in + 2 * PD - KD) // SD + 1
        H_out = (H_in + 2 * PH - KH) // SH + 1
        W_out = (W_in + 2 * PW - KW) // SW + 1

        w = self.conv3d.weight.detach().contiguous()
        cb = self.conv3d.bias.detach().contiguous()
        bpar = self.bias.detach().reshape(-1).contiguous()

        out = torch.empty((N, C_out, D_out, H_out, W_out), dtype=x.dtype, device=x.device)
        xf = x.contiguous()

        BH = triton.next_power_of_2(H_out)
        BW = triton.next_power_of_2(W_out)

        grid = (D_out, C_out, N)
        _conv3d_relu_bias_kernel[grid](
            xf, w, cb, bpar, out,
            C_in, D_in, H_in, W_in,
            C_out, KD, KH, KW,
            D_out, H_out, W_out,
            SD, SH, SW,
            PD, PH, PW,
            BH=BH, BW=BW,
        )
        return out
