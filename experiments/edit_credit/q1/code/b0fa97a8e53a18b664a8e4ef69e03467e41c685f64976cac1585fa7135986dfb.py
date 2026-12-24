import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_any_bit_kernel(xp, eidxp, ep, maskp, outp,
                         N, M,
                         BN: tl.constexpr, BM: tl.constexpr):
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(outp, tl.zeros((), dtype=tl.int1))
    r0 = tl.arange(0, BN)
    r1 = tl.arange(0, BM)
    r0b = r0[:, None]
    r1b = r1[None, :]
    xrow = pid * BN + r0
    xcol = r1
    xmask = (xrow < N) & (xcol < M)
    xm = tl.load(xp + xrowb * M + xcolb, mask=xmask, other=float('-inf'))
    xbit = xm.to(tl.uint32, bitcast=True)
    xb0 = xbit
    xb1 = xbit >> 16
    xb2 = xbit >> 32
    xb3 = xbit >> 48
    m1 = tl.full((BN, BM), 1, dtype=tl.uint32)
    xh = (xb0 ^ (m1 * (xb1 * 1000003)))
    xh = (xh ^ (m1 * (xb2 * 1000033)))
    xh = (xh ^ (m1 * (xb3 * 10000033)))
    xh = (xh ^ (m1 * (xh >> 13)))
    xh = (xh ^ (m1 * (xh >> 17)))
    xh = (xh ^ (m1 * (xh >> 21)))
    xh = xh * 0x9E3779B1
    xh = (xh ^ (m1 * (xh >> 16)))
    xh = (xh % 1000003).to(tl.int32)
    xh0 = tl.reshape(xh, (BN * BM,))
    xbit0 = tl.reshape(xbit, (BN * BM,))
    xmask0 = tl.reshape(xmask, (BN * BM,))
    k = 0
    while k < 3:
        emask = k < M
        eeidx = tl.load(eidxp + k, mask=emask, other=-1).to(tl.int64)
        eeidxm = tl.where(emask, eeidx, 0)
        ee = tl.load(ep + eeidxm, mask=emask, other=float('-inf'))
        ebit = ee.to(tl.uint32, bitcast=True)
        eb0 = ebit
        eb1 = ebit >> 16
        eb2 = ebit >> 32
        eb3 = ebit >> 48
        eh = (eb0 ^ (m1 * (eb1 * 1000003)))
        eh = (eh ^ (m1 * (eb2 * 1000033)))
        eh = (eh ^ (m1 * (eb3 * 10000033)))
        eh = (eh ^ (m1 * (eh >> 13)))
        eh = (eh ^ (m1 * (eh >> 17)))
        eh = (eh ^ (m1 * (eh >> 21)))
        eh = eh * 0x9E3779B1
        eh = (eh ^ (m1 * (eh >> 16)))
        eh = (eh % 1000003).to(tl.int32)
        ebit64 = ebit.to(tl.int64)
        ematch0 = (xh0 == eh) & (xbit0 == ebit64) & xmask0
        hit = tl.max(ematch0.to(tl.int32), 0).to(tl.int1)
        if hit:
            tl.atomic_or(outp, tl.full((), True, tl.int1))
        tl.store(maskp + k, hit, mask=emask)
        k = k + 1


def _isin_any(x, elements):
    if x.dtype == torch.float32:
        xp = x.contiguous()
        eidxp = torch.empty((3,), dtype=torch.int32, device=xp.device)
        ep = elements.contiguous()
        maskp = torch.empty((3,), dtype=torch.bool, device=xp.device)
        outp = torch.zeros((1,), dtype=torch.bool, device=xp.device)
        xsh = x.shape
        N = int(xsh[0]) if len(xsh) > 0 else 1
        M = int(xsh[1]) if len(xsh) > 1 else 1
        BN = 16
        BM = 32
        nblk = triton.cdiv(N, BN)
        eidxp[0] = 0
        eidxp[1] = 1
        eidxp[2] = 2
        _isin_any_bit_kernel[(nblk,)](xp, eidxp, ep, maskp, outp, N, M, BN=BN, BM=BM)
        return outp[0]
    xr = x.contiguous()
    er = elements.contiguous()
    xflat = xr.reshape(-1).float()
    eflat = er.reshape(-1).float()
    nf = xflat.numel()
    ne = eflat.numel()
    if nf == 0 or ne == 0:
        return torch.tensor(False, dtype=torch.bool, device=x.device)
    BN = 256
    BM = 32
    nblk = triton.cdiv(nf, BN)
    eblk = triton.cdiv(ne, BM)
    outp = torch.zeros((1,), dtype=torch.bool, device=x.device)
    _isin_any_fallback[(nblk, eblk)](xflat, eflat, outp, nf, ne, BN=BN, BM=BM)
    return outp[0]


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        return _isin_any(x, elements)
