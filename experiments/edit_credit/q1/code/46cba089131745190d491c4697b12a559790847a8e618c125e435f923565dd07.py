import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ct2d_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    IC, OC, H, W, OH, OW, KH, KW,
    s0, s1, p0, p1,
    TH, TW, TIK, TKH, TKW,
    BLOCK_OC, N_OH, N_OW, N_OC,
):
    pid = tl.program_id(0)
    oc0 = (pid % N_OC) * BLOCK_OC
    rem = pid // N_OC
    ow0 = (rem % N_OW) * TW
    oh0 = (rem // N_OW) % N_OH
    b = rem // N_OH

    oh = oh0 + tl.arange(0, TH)
    ow = ow0 + tl.arange(0, TW)
    oc = oc0 + tl.arange(0, BLOCK_OC)
    ik = tl.arange(0, TIK)
    kh = tl.arange(0, TKH)
    kw = tl.arange(0, TKW)

    HW = H * W
    OHW = OW * OH
    KHW = KH * KW

    acc = tl.zeros((BLOCK_OC, TH * TW), dtype=x_ptr.dtype.element_ty)

    for i0 in range(0, IC, TIK):
        ih = oh[:, None] * s0 - p0 + kh[None, :]
        iw = ow[:, None] * s1 - p1 + kw[None, :]
        valid = ((ih >= 0) & (ih < H) & (iw >= 0) & (iw < W) & (ik < IC))
        x2d = tl.load(x_ptr + b * (IC * HW) + (i0 + ik) * HW
                      + tl.where(valid, ih, 0) * W
                      + tl.where(valid, iw, 0),
                      mask=valid, other=0.0)
        w = tl.load(w_ptr + (i0 + ik)[None, :] * (OC * KHW)
                    + oc[:, None] * KHW
                    + kh[None, :, None] * KW
                    + kw[None, :, None])
        acc = acc + tl.dot(x2d, w)

    val = -acc
    if bias_ptr is not None:
        bias = tl.load(bias_ptr + oc)
        val = val + bias[None, :]
    out_idx = b * (OC * OHW) + oc[:, None] * OHW + oh[None, :] * OW + ow
    store_mask = (oc[:, None] < OC) & (oh[None, :] < OH) & (ow < OW)[None, :]
    tl.store(out_ptr + out_idx, val, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 output_padding, bias):
        super().__init__()
        if stride is None:
            stride = 1
        if padding is None:
            padding = 0
        if output_padding is None:
            output_padding = 0
        self._bias = bool(bias)
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding, bias=bias,
        )
        self._conv = self.conv_transpose

    def forward(self, x):
        conv = self._conv
        weight = conv.weight.data
        bias = conv.bias.data if self._bias else None
        N, IC, H, W = x.shape
        OC = weight.shape[0]
        KH = weight.shape[2]
        KW = weight.shape[3]
        s0 = conv.stride[0]
        s1 = conv.stride[1]
        p0 = conv.padding[0]
        p1 = conv.padding[1]
        op0 = conv.output_padding[0]
        op1 = conv.output_padding[1]
        OH = (H - 1) * s0 - 2 * p0 + KH + op0
        OW = (W - 1) * s1 - 2 * p1 + KW + op1
        device = x.device
        out = torch.empty((N, OC, OH, OW), device=device, dtype=x.dtype)

        TIK = triton.next_power_of_2(IC)
        TKH = triton.next_power_of_2(KH)
        TKW = triton.next_power_of_2(KW)
        if TKW < 16:
            TKW = 16
        BLOCK_OC = min(8, OC)
        n_oc = (OC + BLOCK_OC - 1) // BLOCK_OC
        w_t = weight.permute(1, 0, 2, 3).contiguous()  # [IC, OC, KH, KW]

        chosen = None
        for TH in (16, 8, 4, 2, 1):
            for TW in (16, 8, 4, 2, 1):
                if TH * TW <= 32:
                    n_oh = (OH + TH - 1) // TH
                    n_ow = (OW + TW - 1) // TW
                    if N * n_oh * n_ow * n_oc <= 65535:
                        chosen = (TH, TW, n_oh, n_ow)
                        break
            if chosen is not None:
                break
        if chosen is None:
            chosen = (1, 1, OH, OW)
        TH, TW, n_oh, n_ow = chosen

        grid = (N * n_oh * n_ow * n_oc,)
        _ct2d_kernel[grid](
            x, w_t, bias, out,
            IC, OC, H, W, OH, OW, KH, KW,
            s0, s1, p0, p1,
            TH, TW, TIK, TKH, TKW,
            BLOCK_OC, n_oh, n_ow, n_oc,
        )
        return out
