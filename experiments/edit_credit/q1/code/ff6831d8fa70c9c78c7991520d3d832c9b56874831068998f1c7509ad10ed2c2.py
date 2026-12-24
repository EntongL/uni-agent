import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _kern_gemm_relu(Xd, Wd, Bd, Od,
                    iM, iN, iK,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)

    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk0 = tl.arange(0, BK)

    vM = rm < iM
    vN = rn < iN

    px = Xd + rm[:, None] * iK + rk0[None, :]
    pw = Wd + rn[None, :] * iK + rk0[:, None]

    ac = tl.zeros((BM, BN), dtype=tl.float32)
    nsteps = (iK + BK - 1) // BK
    for ii in range(nsteps):
        kk_abs = ii * BK + rk0
        okK = kk_abs < iK
        mX = vM[:, None] & okK[None, :]
        mW = okK[:, None] & vN[None, :]
        xa = tl.load(px, mask=mX, other=0.0)
        wb = tl.load(pw, mask=mW, other=0.0)
        ac = tl.dot(xa, wb, ac)
        px = px + BK
        pw = pw + BK

    bv = tl.load(Bd + rn, mask=vN, other=0.0)
    ac = ac + bv[None, :]
    ac = tl.maximum(ac, 0.0)

    po = Od + rm[:, None] * iN + rn[None, :]
    mo = vM[:, None] & vN[None, :]
    tl.store(po, ac, mask=mo)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias)
        self._Nf = out_features
        self._Kf = in_features
        self._hb = bool(bias)

    def forward(self, xin):
        xc = xin.contiguous()
        iM = int(xc.shape[0])
        iK = self._Kf
        iN = self._Nf
        Wp = self.linear.weight
        Bp = self.linear.bias if self._hb else Wp

        outt = xc.new_empty((iM, iN))

        # Block sizes: avoid Python max()/min() builtins
        # For typical GEMM shapes, use fixed reasonable tiles
        BMc = 16
        BNc = 64
        BKc = 64
        # Adjust if dimensions are smaller than block
        if iM < BMc:
            BMc = triton.next_power_of_2(iM) if iM > 1 else 2
        if iN < BNc:
            BNc = triton.next_power_of_2(iN) if iN > 1 else 2
        if iK < BKc:
            BKc = triton.next_power_of_2(iK) if iK > 1 else 2
        # Ensure tl.dot minimum dimensions of 16
        if BMc < 16:
            BMc = 16
        if BNc < 16:
            BNc = 16
        if BKc < 16:
            BKc = 16

        gr = (triton.cdiv(iM, BMc), triton.cdiv(iN, BNc))
        _kern_gemm_relu[gr](xc, Wp, Bp, outt, iM, iN, iK,
                            BM=BMc, BN=BNc, BK=BKc)
        return outt
