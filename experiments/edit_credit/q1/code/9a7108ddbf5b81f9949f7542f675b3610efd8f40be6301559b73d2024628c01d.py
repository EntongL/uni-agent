import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv3d_nchw_kernel(
    X, W, Y,
    B, C, D, H, Wd,
    OD, OH, OW,
    KD, KH, KW,
    SD, SH, SW,
    PD, PH, PW,
    DD, DH, DW,
    NUM_TILES,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    m = tl.arange(0, BLOCK_M)
    n = tl.arange(0, BLOCK_N)
    k = tl.arange(0, BLOCK_K)

    for t in range(pid, NUM_TILES, nprog):
        # decompose t -> (b, od, oh, ow)
        ow = t % OW
        tmp = t // OW
        oh = tmp % OH
        od = tmp // OH
        b = od // OD

        # input spatial coords (dilated)
        x_id = od * SD - PD
        x_ih = oh * SH - PH
        x_iw = ow * SW - PW

        # weight spatial coords
        w_id = KD - 1 - DD * od
        w_ih = KH - 1 - DH * oh
        w_iw = KW - 1 - DW * ow

        x_in = (x_id >= 0) & (x_id < D) & (x_ih >= 0) & (x_ih < H) & (x_iw >= 0) & (x_iw < Wd)
        w_in = (w_id >= 0) & (w_id < KD) & (w_ih >= 0) & (w_ih < KH) & (w_iw >= 0) & (w_iw < KW)

        # base offsets (vector over m)
        x_base = ((b * C) * D + x_id) * H * Wd + x_ih * Wd + x_iw
        w_base = ((0 * C) * KD + w_id) * KH * KW + w_ih * KW + w_iw
        w_base = w_base + n * 0

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
        for ic in range(0, C):
            for id_ in range(0, KD):
                for ih in range(0, KH):
                    for iw in range(0, KW):
                        x_off = x_base + ic * D * H * Wd + id_ * H * Wd + ih * Wd + iw
                        w_off = w_base + (ic * KD + id_) * KH * KW + ih * KW + iw
                        x = tl.load(X + x_off, mask=x_in, other=0.0)
                        w = tl.load(W + w_off, mask=w_in, other=0.0)
                        acc += x[:, None] * w[None, :]

        y_off = ((b * C + n[None, :]) * OD + od) * OH * OW + oh * OW + ow[m[:, None]]
        y_mask = (t < B * OD * OH * OW) & (n[None, :] < C)
        tl.store(Y + y_off, acc, mask=y_mask)


class ModelNew(nn.Module):
    def __init__(self, conv_params, conv3d_params):
        super().__init__()
        self.conv3d = nn.Conv3d(**conv3d_params)
        self.conv = nn.Conv2d(**conv_params)
        self._w = None
        self._meta = None

    def forward(self, x):
        if self._w is None:
            self._w = self.conv3d.weight.detach().contiguous()
            self._meta = self._conv_meta(x)
        return self._run(x)

    def _conv_meta(self, x):
        B, C, D, H, Wd = x.shape
        w = self.conv3d.weight
        KD, KH, KW = w.shape[2], w.shape[3], w.shape[4]
        SD, SH, SW = self.conv3d.stride
        PD, PH, PW = self.conv3d.padding
        DD, DH, DW = self.conv3d.dilation
        out_od = (D + 2 * PD - DD * (KD - 1) - 1) // SD + 1
        out_oh = (H + 2 * PH - DH * (KH - 1) - 1) // SH + 1
        out_ow = (Wd + 2 * PW - DW * (KW - 1) - 1) // SW + 1
        return (B, C, D, H, Wd, out_od, out_oh, out_ow, KD, KH, KW,
                SD, SH, SW, PD, PH, PW, DD, DH, DW)

    def _run(self, x):
        (B, C, D, H, Wd, out_od, out_oh, out_ow, KD, KH, KW,
         SD, SH, SW, PD, PH, PW, DD, DH, DW) = self._meta
        w = self._w
        out = torch.empty((B, C, out_od, out_oh, out_ow), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        num_tiles = B * out_od * out_oh * out_ow
        grid = (256,)
        _conv3d_nchw_kernel[grid](
            x, w, out,
            B, C, D, H, Wd,
            out_od, out_oh, out_ow,
            KD, KH, KW,
            SD, SH, SW,
            PD, PH, PW,
            DD, DH, DW,
            num_tiles,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
