import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(
    x_ptr,
    out_ptr,
    C, H, W,
    KH, KW,
    DH, DW,
    PH, PW,
    SH, SW,
    OH, OW,
    TOTAL,
    C2: tl.constexpr,
    H2, W2,
    CSTRIDE,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for pid in tl.range(pid, TOTAL, nprog):
        n = pid // (OH * OW)
        rem = pid % (OH * OW)
        oh = rem // OW
        ow = rem % OW

        # receptive field origin in padded coords
        y_min = oh * SH - PH
        x_min = ow * SW - PW

        res = tl.full((), 1e30, dtype=x_ptr.dtype.element_ty)

        # iterate kernel positions, then vector-load across channels
        for kh in range(KH):
            for kw in range(KW):
                py = y_min + kh * DH
                px = x_min + kw * DW
                # valid padded rows/cols
                valid_h = (py >= 0) & (py < H2)
                valid_w = (px >= 0) & (px < W2)
                # convert to original coords
                ih = py - PH
                iw = px - PW
                in_h = (ih >= 0) & (ih < H)
                in_w = (iw >= 0) & (iw < W)
                ok = valid_h & valid_w & in_h & in_w
                if ok:
                    base = (n * C + ih) * CSTRIDE + iw
                    cidx = tl.arange(0, C2)
                    offs = base + cidx * CSTRIDE
                    val = tl.load(x_ptr + offs, mask=cidx < C, other=1e30)
                    res = tl.minimum(res, tl.min(val, 0))

        out_off = (n * OH + oh) * OW + ow
        tl.store(out_ptr + out_off, res)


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

        C2 = triton.next_power_of_2(max(1, C))
        TOTAL = N * OH * OW

        grid = (256,)
        _unfold_min_kernel[grid](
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
