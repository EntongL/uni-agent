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
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # ---- decode output spatial coords from linear m index ----
    m = offs_m
    w = m % OUT_W
    h = (m // OUT_W) % OUT_H
    d = (m // (OUT_W * OUT_H)) % OUT_D
    n = m // (OUT_W * OUT_H * OUT_D)

    # ---- decode output channel from linear n index ----
    oc = offs_n

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for kd in range(KD):
        for kh in range(KH):
            for kw in range(KW):
                for c in range(C):
                    in_d = d * SD + (kd - PD) * DD
                    in_h = h * SH + (kh - PH) * DH
                    in_w = w * SW + (kw - PW) * DW

                    valid = (in_d >= 0) & (in_d < D) & \
                            (in_h >= 0) & (in_h < H) & \
                            (in_w >= 0) & (in_w < W) & \
                            (oc < OUT_C)

                    # x[n, c, in_d, in_h, in_w]
                    x_off = ((n * C + c) * D + in_d) * H * W + in_h * W + in_w
                    xv = tl.load(x_ptr + x_off, mask=valid, other=0.0)

                    # w[oc, c, kd, kh, kw]
                    w_off = ((oc * C + c) * KD + kd) * KH * KW + kh * KW + kw
                    wv = tl.load(w_ptr + w_off, mask=(oc < OUT_C), other=0.0)

                    acc += xv * wv

    if HAS_BIAS:
        bias = tl.load(b_ptr + oc, mask=(oc < OUT_C), other=0.0)
        acc += bias[None, :]

    # ---- triu mask: torch.triu keeps the upper triangle, i.e. row(h) <= col(w) ----
    triu_mask = (h[:, None] <= w[None, :])
    acc = tl.where(triu_mask, acc, 0.0)

    # ---- store out[n, oc, d, h, w] ----
    out_off = ((n * OUT_C + oc[None, :]) * OUT_D + d[:, None]) * OUT_H * OUT_W \
        + h[:, None] * OUT_W + w[None, :]
    out_mask = (m < OUT_D * OUT_H * OUT_W)[:, None] & (oc < OUT_C)[None, :]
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

        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(OUT_D * OUT_H * OUT_W, BLOCK_M), triton.cdiv(OUT_C, BLOCK_N))

        _conv3d_triu_kernel[grid](
            x, w, b, out,
            N, C, D, H, W,
            KD, KH, KW,
            SD, SH, SW,
            PD, PH, PW,
            DD, DH, DW,
            OUT_C, OUT_D, OUT_H, OUT_W,
            self.bias,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
