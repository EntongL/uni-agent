import torch
from torch import nn
import triton
import triton.language as tl


@triton.jit
def _roll_nd_kernel(
    Xp, Op,
    iC, iH, iW,
    sC, sH,
    HW,
    BLOCK_C: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # grid: (0) packs (c_tile, h_tile); (1) packs (b, w)
    pid_ch = tl.program_id(0)
    pid_bw = tl.program_id(1)

    nW = iW
    b = pid_bw // nW
    w = pid_bw % nW

    nHT = tl.cdiv(iH, BLOCK_H)
    ct = pid_ch // nHT
    ht = pid_ch % nHT

    c0 = ct * BLOCK_C
    h0 = ht * BLOCK_H

    oc = c0 + tl.arange(0, BLOCK_C)
    oh = h0 + tl.arange(0, BLOCK_H)

    mask_c = oc < iC
    mask_h = oh < iH
    mask2d = mask_c[:, None] & mask_h[None, :]

    # torch.roll cumulative: output[j] = input[(j - shift) % size]
    sc = (oc - sC) % iC
    sh = (oh - sH) % iH

    base_b = b * (iC * HW)
    # DEST flat offset uses oc, oh ; SOURCE flat offset uses sc, sh
    dst_off = base_b + oc[:, None] * HW + oh[None, :] * iW + w
    src_off = base_b + sc[:, None] * HW + sh[None, :] * iW + w

    x = tl.load(Xp + src_off, mask=mask2d, other=0.0)
    tl.store(Op + dst_off, x, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_modules, shift):
        super().__init__()
        self.module_dict = nn.ModuleDict(input_modules)
        self.shift = shift
        self._n_mod = len(input_modules)

    def forward(self, x):
        N = self._n_mod
        if isinstance(self.shift, (tuple, list)):
            s1 = self.shift[0]
            s2 = self.shift[1] if len(self.shift) > 1 else 0
        else:
            s1 = self.shift
            s2 = 0
        eff1 = N * s1
        eff2 = N * s2

        x = x.contiguous()
        shp = x.shape
        if x.dim() == 4:
            B, C, H, W = shp
            x4 = x
            was4 = True
        else:
            lead = 1
            for d in shp[:-3]:
                lead *= int(d)
            B, C, H, W = lead, int(shp[-3]), int(shp[-2]), int(shp[-1])
            x4 = x.reshape(B, C, H, W)
            was4 = False

        out = torch.empty_like(x4)

        BC = 4
        BH = 4
        nCT = triton.cdiv(C, BC)
        nHT = triton.cdiv(H, BH)
        grid0 = nCT * nHT
        grid1 = B * W

        _roll_nd_kernel[(grid0, grid1)](
            x4, out,
            C, H, W,
            eff1 % C, eff2 % H,
            H * W,
            BLOCK_C=BC, BLOCK_H=BH,
        )
        if was4:
            return out
        return out.reshape(shp)


def get_inputs():
    return [torch.randn(1, 3, 224, 224)]


def get_init_inputs():
    input_modules = {
        "conv1": nn.Conv2d(3, 64, kernel_size=3, padding=1),
        "pool1": nn.MaxPool2d(kernel_size=2, stride=2),
        "conv2": nn.Conv2d(64, 128, kernel_size=3, padding=1),
        "pool2": nn.MaxPool2d(kernel_size=2, stride=2),
    }
    return [input_modules, (1, 1)]
