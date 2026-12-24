import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv2d_sigmoid_kernel(xp, wp, bp, yp,
                           OC_T, OC: tl.constexpr, IC: tl.constexpr,
                           KH: tl.constexpr, KW: tl.constexpr,
                           SH: tl.constexpr, SW: tl.constexpr,
                           PH: tl.constexpr, PW: tl.constexpr,
                           H, W, OH, OW,
                           BM: tl.constexpr, KT: tl.constexpr):
    pid_m = tl.program_id(0)
    m = pid_m * BM + tl.arange(0, BM)
    m_mask = m < OH * OW
    oh = m // OW
    ow = m - oh * OW
    ph = oh * SH - PH
    pw = ow * SW - PW

    oc = tl.arange(0, OC_T)
    ocm = oc < OC
    kha = tl.arange(0, KT)
    kwc = tl.arange(0, KT)
    khm = kha < KH
    kwm = kwc < KW

    xh = ph[:, None] + kha[None, :] * SH
    xw = pw[:, None] + kwc[None, :] * SW
    xvm = (xh >= 0) & (xh < H) & (xw >= 0) & (xw < W) & khm[None, :] & kwm[None, :]
    xp0 = xp + (xh * W + xw)
    acc = tl.zeros((OC_T, BM), dtype=tl.float32)
    for ic in range(IC):
        xv = tl.load(xp0 + ic * H * W, mask=xvm, other=0.0)
        wptr = wp + oc[:, None, None] * (IC * KH * KW) + ic * (KH * KW) + kha[None, :, None] * KW + kwc[None, None, :]
        wv = tl.load(wptr, mask=khm[:, None] & kwm[None, :], other=0.0)
        acc += tl.sum(xv[:, None, :, :] * wv[None, :, :, :], 2)

    bv = tl.load(bp + oc, mask=ocm, other=0.0)
    sig = tl.sigmoid(acc + bv[:, None])
    om3 = ocm[:, None] & m_mask[None, :]
    optr = yp + oc[:, None] * (OH * OW) + m[None, :]
    tl.store(optr, sig, mask=om3)


@triton.jit
def _ocmin_kernel(yp, op,
                  OHOW, OC_T: tl.constexpr, BM: tl.constexpr):
    pid_m = tl.program_id(0)
    hw = pid_m * BM + tl.arange(0, BM)
    mm = hw < OHOW
    oc = tl.arange(0, OC_T)
    v = tl.load(yp + oc[:, None] * OHOW + hw[None, :], mask=mm[None, :], other=1.0)
    r = tl.min(v, 0)
    tl.store(op + hw, r, mask=mm)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding, bias=False)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, IC, H, W = x.shape
        dev = x.device
        OC = self.conv.out_channels
        KH = self.conv.kernel_size[0]
        KW = self.conv.kernel_size[1]
        SH = self.conv.stride[0]
        SW = self.conv.stride[1]
        PH = self.conv.padding[0]
        PW = self.conv.padding[1]
        OH = (H + 2 * PH - KH) // SH + 1
        OW = (W + 2 * PW - KW) // SW + 1
        OHOW = OH * OW

        OC_T = triton.next_power_of_2(OC)
        KT = triton.next_power_of_2(max(KH, KW))
        BM = 32
        OHOW_BLOCKS = triton.cdiv(OHOW, BM)

        x3 = x.reshape(B, IC, H * W).permute(1, 0, 2).reshape(IC, B, H * W).reshape(B * IC, H * W).contiguous()
        wp = self.conv.weight.detach().float().contiguous()
        bp = self.bias.detach().float().reshape(-1).contiguous()
        ybuf = torch.empty((B, OC_T, OHOW), dtype=torch.float32, device=dev)
        out = torch.empty((B, OHOW), dtype=torch.float32, device=dev)

        for b in range(B):
            xb_b2 = x3[b * IC]
            yb = ybuf[b].reshape(OC_T, OHOW)
            _conv2d_sigmoid_kernel[(OHOW_BLOCKS,)](
                xb_b2, wp, bp, yb,
                OC_T, OC=OC, IC=IC, KH=KH, KW=KW, SH=SH, SW=SW, PH=PH, PW=PW,
                H=H, W=W, OH=OH, OW=OW, BM=BM, KT=KT,
            )
            _ocmin_kernel[(OHOW_BLOCKS,)](
                yb, out[b], OHOW, OC_T=OC_T, BM=BM,
            )

        return out.reshape(B, OH, OW)


def get_inputs():
    return [torch.randn(batch_size, in_channels, height, width)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, bias_shape]


batch_size = 128
in_channels = 3
out_channels = 16
height, width = 32, 32
kernel_size = 3
stride = 1
padding = 1
bias_shape = (out_channels, 1, 1)
