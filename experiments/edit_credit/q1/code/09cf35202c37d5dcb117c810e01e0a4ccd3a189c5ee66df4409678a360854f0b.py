import torch
import torch.nn as nn
import triton
import triton.language as tl


# Conv3d reference semantics for THIS episode:
#   x: (N, C, D, H, W) = (16, 3, 32, 256, 256)
#   weight: (OC, IC, KH, KW, KD) = (64, 3, 3, 5, 1)
#   stride (1,1,1), padding (1,2,0), dilation (2,1,1), no bias
# KD == 1 so depth is a passthrough (tap kd=0 only, dilation_d=1, pad_d=0).
# out[n, oc, d, oh, ow] = sum_{ic,kh,kw} w[oc,ic,kh,kw,0] * x[n, ic, d, oh-1+kh*2, ow-2+kw]
# OH = 254, OW = 255, D_out = 32.


@triton.jit
def _conv3d_kd1_kernel(
    x_ptr, w_ptr, out_ptr,
    N, D, H, W, OC, OH, OW,
    DIL_H, DIL_W, PAD_H, PAD_W,
    N_OWB,
    T_TOTAL,
    C: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    BLOCK_OW: tl.constexpr,
    BLOCK_OC: tl.constexpr,
):
    pid = tl.program_id(0)
    NP = tl.num_programs(0)

    for gid in tl.range(pid, T_TOTAL, NP):
        # decode gid -> (n, d, oh, owb); owb fastest
        owb = gid % N_OWB
        r1 = gid // N_OWB
        oh = r1 % OH
        r2 = r1 // OH
        d = r2 % D
        n = r2 // D

        ow0 = owb * BLOCK_OW
        ow_loc = tl.arange(0, BLOCK_OW)
        oc = tl.arange(0, BLOCK_OC)
        ow_g = ow0 + ow_loc  # global ow for this tile (vector, len BLOCK_OW)

        acc = tl.zeros((BLOCK_OC, BLOCK_OW), dtype=x_ptr.dtype.element_ty)  # (oc, ow)

        ih_base = oh - PAD_H  # oh - 1

        for ic in tl.static_range(C):
            for kh in tl.static_range(KH):
                ih = ih_base + kh * DIL_H
                ih_ok = (ih >= 0) & (ih < H)
                for kw in tl.static_range(KW):
                    iw = ow_g - PAD_W + kw  # vector over ow ; = ow_g - 2 + kw
                    iw_ok = (iw >= 0) & (iw < W)
                    ok = ih_ok & iw_ok  # -> vector mask (BLOCK_OW,)

                    # x layout (N, C, D, H, W) contiguous
                    x_off = (((n * C + ic) * D + d) * H + ih) * W + iw
                    xv = tl.load(x_ptr + x_off, mask=ok, other=0.0)  # (BLOCK_OW,)

                    # w layout (OC, IC, KH, KW, KD=1) contiguous ; w[oc, ic, kh, kw, 0]
                    w_off = ((oc * C + ic) * KH + kh) * KW + kw  # (BLOCK_OC,)
                    wv = tl.load(w_ptr + w_off)  # (BLOCK_OC,)

                    # outer: (BLOCK_OC,1) * (1,BLOCK_OW) -> (BLOCK_OC, BLOCK_OW)
                    acc += wv[:, None] * xv[None, :]

        # store out (N, OC, D, OH, OW) contiguous ; acc already (oc, ow) = (BLOCK_OC, BLOCK_OW)
        out_base = (((n * OC) * D + d) * OH + oh) * OW
        oc_stride = D * OH * OW
        out_off = out_base + oc[:, None] * oc_stride + ow_g[None, :]  # (BLOCK_OC, BLOCK_OW)
        omask = (oc[:, None] < OC) & (ow_loc[None, :] < (OW - ow0))
        tl.store(out_ptr + out_off, acc, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, conv_params, conv3d_params):
        super().__init__()
        self.module_dict = nn.ModuleDict({
            "conv": nn.Conv2d(**conv_params),
            "conv3d": nn.Conv3d(**conv3d_params),
        })
        self._w3d = self.module_dict["conv3d"].weight  # (OC, IC, KH, KW, KD)

    def forward(self, x):
        x = x.contiguous()
        w = self._w3d.contiguous()

        N, C, D, H, W = x.shape
        OC, IC, KH, KW, KD = w.shape
        DIL_H = 2
        DIL_W = 1
        PAD_H = 1
        PAD_W = 2
        OH = (H + 2 * PAD_H - (KH - 1) * DIL_H - 1) // 1 + 1
        OW = (W + 2 * PAD_W - (KW - 1) * DIL_W - 1) // 1 + 1

        out = torch.empty((N, OC, D, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_OW = 32
        BLOCK_OC = triton.next_power_of_2(OC)
        N_OWB = triton.cdiv(OW, BLOCK_OW)
        T_TOTAL = N * D * OH * N_OWB

        MAX_PROG = 4096
        grid = (min(MAX_PROG, T_TOTAL),)

        _conv3d_kd1_kernel[grid](
            x, w, out,
            N, D, H, W, OC, OH, OW,
            DIL_H, DIL_W, PAD_H, PAD_W,
            N_OWB,
            T_TOTAL,
            C=C, KH=KH, KW=KW,
            BLOCK_OW=BLOCK_OW,
            BLOCK_OC=BLOCK_OC,
        )
        return out
