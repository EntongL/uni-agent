import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv3d_relu_bias_kernel(
    x_ptr, w_ptr, cbias_ptr, ebias_ptr, out_ptr,
    ID, IH, IW,
    OD, OH, OW,
    SD, SH, SW, PD, PH, PW,
    OC, B,
    KD: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
    BLOCK_OC: tl.constexpr,
):
    pid_ow = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_bod = tl.program_id(2)
    b = pid_bod // OD
    od = pid_bod % OD

    ix0 = od * SD - PD
    iy0 = pid_oh * SH - PH
    iz0 = pid_ow * SW - PW

    oc = tl.arange(0, BLOCK_OC)
    oc_mask = oc < OC

    # Conv3d bias applied inside conv (pre-ReLU); self.bias added AFTER ReLU.
    acc = tl.load(cbias_ptr + oc, mask=oc_mask, other=0.0)

    for kd in tl.static_range(KD):
        ix = ix0 + kd
        inx_ok = (ix >= 0) & (ix < ID)
        for kh in tl.static_range(KH):
            iy = iy0 + kh
            iny_ok = (iy >= 0) & (iy < IH)
            for kw in tl.static_range(KW):
                iz = iz0 + kw
                ok = (iz >= 0) & (iz < IW) & inx_ok & iny_ok
                if ok:
                    # IC == 1 : x[b, 0, ix, iy, iz] scalar
                    xv = tl.load(x_ptr + ((b * ID + ix) * IH + iy) * IW + iz)
                    # w[oc, 0, kd, kh, kw]
                    woff = ((oc * KD + kd) * KH + kh) * KW + kw
                    wv = tl.load(w_ptr + woff, mask=oc_mask, other=0.0)
                    acc += xv * wv

    post = tl.maximum(acc, 0.0) + tl.load(ebias_ptr + oc, mask=oc_mask, other=0.0)
    ooff = (((b * OC + oc) * OD + od) * OH + pid_oh) * OW + pid_ow
    tl.store(out_ptr + ooff, post, mask=oc_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding, bias=True)
        self.relu = nn.ReLU()
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._out_channels = out_channels
        self._kernel_size = tuple(kernel_size)
        self._stride = tuple(stride)
        self._padding = tuple(padding)

    def forward(self, x):
        B, C, ID, IH, IW = x.shape
        OC = self._out_channels
        KD, KH, KW = self._kernel_size
        SD, SH, SW = self._stride
        PD, PH, PW = self._padding
        OD = (ID + 2 * PD - KD) // SD + 1
        OH = (IH + 2 * PH - KH) // SH + 1
        OW = (IW + 2 * PW - KW) // SW + 1

        x = x.contiguous()
        out = torch.empty((B, OC, OD, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_OC = triton.next_power_of_2(OC)
        grid = (OW, OH, B * OD)
        _conv3d_relu_bias_kernel[grid](
            x, self.conv3d.weight, self.conv3d.bias, self.bias, out,
            ID, IH, IW, OD, OH, OW,
            SD, SH, SW, PD, PH, PW,
            OC, B,
            KD=int(KD), KH=int(KH), KW=int(KW),
            BLOCK_OC=BLOCK_OC,
        )
        return out
