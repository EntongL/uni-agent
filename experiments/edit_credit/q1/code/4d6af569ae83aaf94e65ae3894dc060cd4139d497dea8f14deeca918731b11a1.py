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
    HWi,  # iC*iH*iW  (per-batch stride)
    BLOCK_C: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # grid axis0 packs (c_tile, h_tile); axis1 packs (b, w)
    pid_ch = tl.program_id(0)
    pid_bw = tl.program_id(1)

    nW = iW
    b = pid_bw // nW
    w = pid_bw - b * nW

    nHT = (iH + BLOCK_H - 1) // BLOCK_H
    ct = pid_ch // nHT
    ht = pid_ch - ct * nHT

    oc = ct * BLOCK_C + tl.arange(0, BLOCK_C)
    oh = ht * BLOCK_H + tl.arange(0, BLOCK_H)

    mC = oc < iC
    mH = oh < iH
    mask2d = mC[:, None] & mH[None, :]

    # torch.roll cumulative translation: out[j] = in[(j - s) mod n].
    # Avoid negative modulo (Ascend backend floormod hazard): s<n, idx<n => idx-s in (-n, n),
    # a single conditional +n yields the true non-negative residue without any '%' on negatives.
    sc = oc - sC
    sc = tl.where(sc < 0, sc + iC, sc)
    sh = oh - sH
    sh = tl.where(sh < 0, sh + iH, sh)

    base_b = b * HWi
    dst = base_b + oc[:, None] * HW + oh[None, :] * iW + w
    src = base_b + sc[:, None] * HW + sh[None, :] * iW + w

    xv = tl.load(Xp + src, mask=mask2d, other=0.0)
    tl.store(Op + dst, xv, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_modules, shift):
        super().__init__()
        self.module_dict = nn.ModuleDict(input_modules)
        self.shift = shift
        self._n_mod = len(input_modules)

    def forward(self, x):
        N = self._n_mod
        if isinstance(self.shift, (tuple, list)):
            s1 = int(self.shift[0])
            s2 = int(self.shift[1]) if len(self.shift) > 1 else 0
        else:
            s1 = int(self.shift)
            s2 = 0
        # sequential torch.roll translations compose additively; reduce per-dim into [0,n)
        eff1 = (N * s1)
        eff2 = (N * s2)

        x = x.contiguous()
        shp = tuple(int(d) for d in x.shape)
        if x.dim() == 4:
            B, C, H, W = shp
            x4 = x
            was4 = True
        else:
            lead = 1
            for d in shp[:-3]:
                lead *= d
            B, C, H, W = lead, shp[-3], shp[-2], shp[-1]
            x4 = x.reshape(B, C, H, W)
            was4 = False

        out = torch.empty_like(x4)

        # reduce effective shifts into [0, n) with python (positive result guaranteed here)
        rC = eff1 % C if C > 0 else 0
        rH = eff2 % H if H > 0 else 0
        # keep non-negative even for negative shifts
        rC = rC % C if C > 0 else 0
        rH = rH % H if H > 0 else 0

        BC = 4
        BH = 4
        nCT = (C + BC - 1) // BC
        nHT = (H + BH - 1) // BH
        grid0 = nCT * nHT
        grid1 = B * W

        _roll_nd_kernel[(grid0, grid1)](
            x4, out,
            C, H, W,
            rC, rH,
            H * W,
            C * H * W,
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
