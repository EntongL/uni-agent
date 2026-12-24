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
    KDSD, KHSH, KWSW,     # tap step multipliers = KD*SD etc handled outside
    BH: tl.constexpr, BW: tl.constexpr,
):
    pid_od = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_n = tl.program_id(2)

    HW_in = H_in * W_in
    HW_out = H_out * W_out

    # base pointer for input n, ic=0 plane handled per ic below
    # output base for (n, oc, od)
    out_base = ((pid_n * C_out + pid_oc) * D_out + pid_od) * HW_out

    # We compute a (BH, BW) tile of (oh, ow) for fixed od=pid_od, oc, n.
    # Here BH covers full H_out, BW covers full W_out (both small). We tile with masks.
    oh0 = tl.arange(0, BH)
    ow0 = tl.arange(0, BW)

    acc = tl.zeros((BH, BW), dtype=torch.float32)

    HWI = H_in * W_in  # plane size for input
    # For tap (kd,kh,kw), ic:
    #   in_d = pid_od*SD + kd - PD
    #   in_h = oh*SH + kh - PH   (oh is output row idx)
    #   in_w = ow*SW + kw - PW
    for kd in tl.range(0, KD):
        for kh in tl.range(0, KH):
            for kw in tl.range(0, KW):
                in_d = pid_od * SD + kd - PD
                dmask = (in_d >= 0) & (in_d < D_in)
                # input weight slice base for (oc, ic=0, kd, kh, kw)
                # loop ic
                for ic in tl.range(0, C_in):
                    wt = tl.load(w_ptr + ((pid_oc * C_in + ic) * KD + kd) * KH * KW + kh * KW + kw)
                    if dmask:
                        # x[n, ic, in_d, in_h, in_w]
                        # in_h = oh*SH + kh - PH ; in_w = ow*SW + kw - PW
                        in_h_base = kh - PH
                        in_w_base = kw - PW
                        # per oh/in_w vectors
                        ih = oh0[:, None] * SH + in_h_base   # (BH,1)
                        iw = ow0[None, :] * SW + in_w_base   # (1,BW)
                        hmask = (ih >= 0) & (ih < H_in)
                        wmask = (iw >= 0) & (iw < W_in)
                        m2d = (hmask & wmask) & dmask
                        # address: n*cin*HWI + ic*HWI + in_d*HWI + in_h*W_in + in_w
                        addr = x_ptr + (pid_n * C_in + ic) * HWI + in_d * HWI + ih * W_in + iw
                        xv = tl.load(addr, mask=m2d, other=0.0)
                        acc += wt * xv

    # add conv bias [oc]
    cbv = tl.load(cb_ptr + pid_oc)
    acc += cbv
    # relu
    acc = tl.maximum(acc, 0.0)
    # add self.bias [oc]
    bv = tl.load(b_ptr + pid_oc)
    acc += bv

    # store tile (oh, ow)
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

        # cache weight/bias pointers as flattened contiguous views lazily in forward

    def forward(self, x):
        N, C_in, D_in, H_in, W_in = x.shape
        C_out = self.out_channels
        KD, KH, KW = self.kernel_size
        SD, SH, SW = self.stride
        PD, PH, PW = self.padding

        D_out = (D_in + 2 * PD - KD) // SD + 1
        H_out = (H_in + 2 * PH - KH) // SH + 1
        W_out = (W_in + 2 * PW - KW) // SW + 1

        w = self.conv3d.weight.detach().contiguous()      # (C_out, C_in, KD, KH, KW)
        cb = self.conv3d.bias.detach().contiguous()       # (C_out,)
        bpar = self.bias.detach().reshape(-1).contiguous()  # (C_out,)

        out = torch.empty((N, C_out, D_out, H_out, W_out), dtype=x.dtype, device=x.device)
        xf = x.contiguous()

        # block sizes: cover H_out x W_out tile; use next_pow2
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
            KD, KH, KW,
            BH=BH, BW=BW,
        )
        return out
