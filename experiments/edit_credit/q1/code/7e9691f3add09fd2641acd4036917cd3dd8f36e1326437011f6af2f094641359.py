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
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Each program handles one (n, oc, d) plane and a (BLOCK_H, BLOCK_W) tile of (h, w).
    # torch.triu on the 5D tensor applies the upper-triangle mask per (n, oc, d) plane,
    # i.e. keep where h <= w within that plane.
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_no = tl.program_id(2)

    n = pid_no // OUT_C
    oc = pid_no % OUT_C

    # combined (d, h) index -> decode d and h
    dh = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    d = dh // OUT_H
    h = dh % OUT_H
    w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

    for kd in range(KD):
        for kh in range(KH):
            for kw in range(KW):
                for c in range(C):
                    in_d = d * SD + (kd - PD) * DD
                    in_h = h * SH + (kh - PH) * DH
                    in_w = w * SW + (kw - PW) * DW

                    valid = (in_d >= 0) & (in_d < D) & \
                            (in_h >= 0) & (in_h < H) & \
                            (in_w >= 0) & (in_w < W)

                    # x[n, c, in_d, in_h, in_w]
                    x_off = ((n * C + c) * D + in_d) * H * W + in_h[:, None] * W + in_w[None, :]
                    xv = tl.load(x_ptr + x_off, mask=valid[:, None], other=0.0)

                    # w[oc, c, kd, kh, kw]
                    w_off = ((oc * C + c) * KD + kd) * KH * KW + kh * KW + kw
                    wv = tl.load(w_ptr + w_off)

                    acc += xv * wv

    if HAS_BIAS:
        bias = tl.load(b_ptr + oc)
        acc += bias

    # ---- triu mask: keep upper triangle of the (h, w) plane, i.e. h <= w ----
    triu_mask = (h[:, None] <= w[None, :])
    acc = tl.where(triu_mask, acc, 0.0)

    # ---- store out[n, oc, d, h, w] ----
    out_off = ((n * OUT_C + oc) * OUT_D + d) * OUT_H * OUT_W + h[:, None] * OUT_W + w[None, :]
    out_mask = (h < OUT_H)[:, None] & (w < OUT_W)[None, :]
    tl.store(out_ptr + out_off, acc, mask=out_mask)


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

        BLOCK_H = 32
        BLOCK_W = 32
        grid = (
            triton.cdiv(OUT_D * OUT_H, BLOCK_H),
            triton.cdiv(OUT_W, BLOCK_W),
            N * OUT_C,
        )

        _conv3d_triu_kernel[grid](
            x, w, b, out,
            N, C, D, H, W,
            KD, KH, KW,
            SD, SH, SW,
            PD, PH, PW,
            DD, DH, DW,
            OUT_C, OUT_D, OUT_H, OUT_W,
            self.bias,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
