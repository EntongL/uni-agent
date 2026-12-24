import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv3d_kernel(
    x_ptr, w_ptr, out_ptr,
    C, D, H, W,
    D_out, H_out, W_out,
    KD, KH, KW,
    SD, SH, SW,
    PD, PH, PW,
    DD, DH, DW,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # spatial output coords for this M tile
    m0 = pid_m * BLOCK_M
    offs_m = m0 + tl.arange(0, BLOCK_M)
    W_out_c = W_out
    H_out_c = H_out
    h_out = offs_m // W_out_c
    w_out = offs_m % W_out_c
    d_out = (offs_m // W_out_c) // H_out_c

    # weight output-channel coords for this N tile
    n0 = pid_n * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # K dimension = C * KD * KH * KW, iterate in BLOCK_K tiles
    K_total = C * KD * KH * KW
    for k0 in range(0, K_total, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        c = offs_k // (KD * KH * KW)
        rem = offs_k % (KD * KH * KW)
        kd = rem // (KH * KW)
        rem2 = rem % (KH * KW)
        kh = rem2 // KW
        kw = rem2 % KW

        # input spatial coords (2-D: M varies over rows, K varies over cols)
        d_in = d_out[:, None] * SD - PD + kd[None, :] * DD
        h_in = h_out[:, None] * SH - PH + kh[None, :] * DH
        w_in = w_out[:, None] * SW - PW + kw[None, :] * DW

        valid = (d_in >= 0) & (d_in < D) & \
                (h_in >= 0) & (h_in < H) & \
                (w_in >= 0) & (w_in < W)

        # clamp in-bounds so every computed pointer is valid (masked lanes still load 0)
        d_in_c = tl.minimum(tl.maximum(d_in, 0), D - 1)
        h_in_c = tl.minimum(tl.maximum(h_in, 0), H - 1)
        w_in_c = tl.minimum(tl.maximum(w_in, 0), W - 1)

        # x index: ((c*D + d_in)*H + h_in)*W + w_in  -> [BLOCK_M, BLOCK_K]
        x_idx = ((c[None, :] * D + d_in_c) * H + h_in_c) * W + w_in_c
        # w index: ((n*C + c)*KD + kd)*KH + kh)*KW + kw -> [BLOCK_N, BLOCK_K]
        w_idx = ((offs_n[:, None] * C + c[None, :]) * KD + kd[None, :]) * KH + kh[None, :] * KW + kw[None, :]

        # x tile: [BLOCK_M, BLOCK_K]
        x_val = tl.load(x_ptr + x_idx, mask=valid, other=0.0)

        # w tile: [BLOCK_N, BLOCK_K]
        w_val = tl.load(w_ptr + w_idx, mask=tl.broadcast_to(valid, (BLOCK_N, BLOCK_K)), other=0.0)

        acc = tl.dot(x_val, tl.trans(w_val), acc)

    # out index: ((n*D_out + d_out)*H_out + h_out)*W_out + w_out -> [BLOCK_N, BLOCK_M]
    out_idx = ((offs_n[:, None] * D_out + d_out[None, :]) * H_out + h_out[None, :]) * W_out + w_out[None, :]
    tl.store(out_ptr + out_idx, acc.to(out_ptr.dtype.element_ty))


def _conv3d_forward(x, weight, KD, KH, KW, SD, SH, SW, PD, PH, PW, DD, DH, DW):
    B, C, D, H, W = x.shape
    O = weight.shape[0]
    D_out = (D + 2 * PD - DD * (KD - 1) - 1) // SD + 1
    H_out = (H + 2 * PH - DH * (KH - 1) - 1) // SH + 1
    W_out = (W + 2 * PW - DW * (KW - 1) - 1) // SW + 1

    out = torch.empty((B, O, D_out, H_out, W_out), device=x.device, dtype=x.dtype)

    BLOCK_M = 32
    BLOCK_N = 32
    BLOCK_K = 32
    grid = (triton.cdiv(D_out * H_out * W_out, BLOCK_M), triton.cdiv(O, BLOCK_N))

    for b in range(B):
        _conv3d_kernel[grid](
            x[b], weight, out[b],
            C, D, H, W,
            D_out, H_out, W_out,
            KD, KH, KW,
            SD, SH, SW,
            PD, PH, PW,
            DD, DH, DW,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
    return out


class ModelNew(nn.Module):
    def __init__(self, conv_params, conv3d_params):
        super().__init__()
        self.conv3d = nn.Conv3d(**conv3d_params)
        self.conv = nn.Conv2d(**conv_params)
        self._KD = self.conv3d.kernel_size[0]
        self._KH = self.conv3d.kernel_size[1]
        self._KW = self.conv3d.kernel_size[2]
        self._SD = self.conv3d.stride[0]
        self._SH = self.conv3d.stride[1]
        self._SW = self.conv3d.stride[2]
        self._PD = self.conv3d.padding[0]
        self._PH = self.conv3d.padding[1]
        self._PW = self.conv3d.padding[2]
        self._DD = self.conv3d.dilation[0]
        self._DH = self.conv3d.dilation[1]
        self._DW = self.conv3d.dilation[2]

    def forward(self, x):
        return _conv3d_forward(
            x, self.conv3d.weight,
            self._KD, self._KH, self._KW,
            self._SD, self._SH, self._SW,
            self._PD, self._PH, self._PW,
            self._DD, self._DH, self._DW,
        )
