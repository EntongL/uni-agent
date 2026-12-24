import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(
    x_ptr,
    out_ptr,
    C, H, W,
    KH: tl.constexpr, KW: tl.constexpr,
    DH, DW,
    PH, PW,
    SH, SW,
    OH, OW,
    TOTAL,
    C2: tl.constexpr,
    H2, W2,
    CSTRIDE,
):
    pid0 = tl.program_id(0)
    nprog = tl.num_programs(0)

    # vector over output columns ow in [0, OW)
    ow = tl.arange(0, C2)
    mow = ow < OW
    cidx = tl.arange(0, C2)

    for tile in tl.range(pid0, TOTAL, nprog):
        n = tile // OH
        oh = tile % OH

        y_min = oh * SH - PH
        x_min = -PW
        x_base = x_ptr + (n * C) * CSTRIDE

        res = tl.full((C2,), 1e30, dtype=x_ptr.dtype.element_ty)

        for kh in tl.static_range(KH):
            for kw in tl.static_range(KW):
                py = y_min + kh * DH
                if (py >= 0) and (py < H2):
                    ih = py - PH
                    if (ih >= 0) and (ih < H):
                        # per-ow x coordinate
                        px = x_min + kw * DW + ow * SW
                        iw = px - PW
                        ok = (px >= 0) & (px < W2) & (iw >= 0) & (iw < W) & mow
                        base = x_base + ih * CSTRIDE + iw
                        offs = base + cidx[None, :] * CSTRIDE
                        val = tl.load(offs, mask=ok[:, None], other=1e30)
                        res = tl.minimum(res, tl.min(val, 1))

        tl.store(out_ptr + (n * OH + oh) * OW + ow, res, mask=mow)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = tuple(kernel_size)
        self.dilation = tuple(dilation)
        self.padding = tuple(padding)
        self.stride = tuple(stride)

    def forward(self, x):
        N, C, H, W = x.shape
        KH, KW = self.kernel_size
        DH, DW = self.dilation
        PH, PW = self.padding
        SH, SW = self.stride

        OH = (H + 2 * PH - DH * (KH - 1) - 1) // SH + 1
        OW = (W + 2 * PW - DW * (KW - 1) - 1) // SW + 1
        H2 = H + 2 * PH
        W2 = W + 2 * PW
        CSTRIDE = H * W

        out = torch.empty((N, OH, OW), device=x.device, dtype=x.dtype)

        C2 = triton.next_power_of_2(max(1, max(C, OW)))
        TOTAL = N * OH

        # fixed grid of 256 programs; loop tiles over (n, oh) with tl.num_programs(0)
        _unfold_min_kernel[(256,)](
            x, out,
            C, H, W,
            KH, KW,
            DH, DW,
            PH, PW,
            SH, SW,
            OH, OW,
            TOTAL,
            C2,
            H2, W2,
            CSTRIDE,
        )
        return out
