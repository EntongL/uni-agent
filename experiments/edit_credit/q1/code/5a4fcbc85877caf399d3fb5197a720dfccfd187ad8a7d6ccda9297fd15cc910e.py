import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv3d_triu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, D, H, W,
    KD, KH, KW,
    SD, SH, SW,
    PD, PH, PW,
    DD, DH, DW,
    OUT_C, OUT_D, OUT_H, OUT_W,
    HAS_BIAS,
):
    # Fixed grid of 256 programs (axis 0); each program loops over (n, oc, d, h, w) tiles.
    # torch.triu on the 5D tensor applies the upper-triangle mask per (n, oc, d) plane,
    # i.e. keep where h <= w within that plane.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    h = tl.arange(0, OUT_H)
    w = tl.arange(0, OUT_W)

    # ---- triu mask: keep upper triangle of the (h, w) plane, i.e. h <= w ----
    triu_mask = (h[:, None] <= w[None, :])

    for t in range(pid, N * OUT_C * OUT_D * OUT_H * OUT_W, nprog):
        # decode tile index t -> (n, oc, d, h, w)
        w_i = t % OUT_W
        rem = t // OUT_W
        h_i = rem % OUT_H
        rem = rem // OUT_H
        d_i = rem % OUT_D
        rem = rem // OUT_D
        oc_i = rem % OUT_C
        n_i = rem // OUT_C

        for kd in range(KD):
            for kh in range(KH):
                for kw in range(KW):
                    for c in range(C):
                        in_d = d_i * SD + (kd - PD) * DD
                        in_h = h_i * SH + (kh - PH) * DH
                        in_w = w_i * SW + (kw - PW) * DW

                        valid = (in_d >= 0) & (in_d < D) & \
                                (in_h >= 0) & (in_h < H) & \
                                (in_w >= 0) & (in_w < W)

                        # x[n_i, c, in_d, in_h, in_w]
                        x_off = ((n_i * C + c) * D + in_d) * H * W + in_h * W + in_w
                        xv = tl.load(x_ptr + x_off, mask=valid, other=0.0)

                        # w[oc_i, c, kd, kh, kw]
                        w_off = ((oc_i * C + c) * KD + kd) * KH * KW + kh * KW + kw
                        wv = tl.load(w_ptr + w_off)

                        val = xv * wv
                        if HAS_BIAS:
                            bias = tl.load(b_ptr + oc_i)
                            val = val + bias

                        # ---- store out[n_i, oc_i, d_i, h_i, w_i] with triu mask ----
                        out_off = ((n_i * OUT_C + oc_i) * OUT_D + d_i) * OUT_H * OUT_W \
                            + h_i * OUT_W + w_i
                        tl.store(out_ptr + out_off, val, mask=triu_mask[h_i, w_i])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.conv3d = nn.Conv3d(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=padding, dilation=dilation, bias=bias,
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = self._as_tuple(stride)
        self.padding = self._as_tuple(padding)
        self.dilation = self._as_tuple(dilation)
        self.bias = bias

    @staticmethod
    def _as_tuple(v):
        if isinstance(v, (tuple, list)):
            return tuple(v)
        return (v, v, v)

    def forward(self, x):
        N, C, D, H, W = x.shape
        KD, KH, KW = self.kernel_size
        SD, SH, SW = self.stride
        PD, PH, PW = self.padding
        DD, DH, DW = self.dilation

        OUT_C = self.out_channels
        OUT_D = (D + 2 * PD - DD * (KD - 1) - 1) // SD + 1
        OUT_H = (H + 2 * PH - DH * (KH - 1) - 1) // SH + 1
        OUT_W = (W + 2 * PW - DW * (KW - 1) - 1) // SW + 1

        out = torch.empty((N, OUT_C, OUT_D, OUT_H, OUT_W), device=x.device, dtype=x.dtype)

        w = self.conv3d.weight
        b = self.conv3d.bias if self.bias else None

        grid = (256,)

        _conv3d_triu_kernel[grid](
            x, w, b, out,
            N, C, D, H, W,
            KD, KH, KW,
            SD, SH, SW,
            PD, PH, PW,
            DD, DH, DW,
            OUT_C, OUT_D, OUT_H, OUT_W,
            self.bias,
        )
        return out
