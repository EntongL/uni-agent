import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _h64(v):
    vv = v.to(tl.uint32, bitcast=True)
    a = vv & 0xFFFF
    b = (vv >> 16) & 0xFFFF
    c = (vv >> 32) & 0xFFFF
    d = (vv >> 48) & 0xFFFF
    p = 1
    h = a * p
    h = h ^ (h >> 5)
    p = p * 1000003
    h = h ^ (b * p)
    h = h ^ (h >> 7)
    p = p * 1000003
    h = h ^ (c * p)
    h = h ^ (h >> 9)
    p = p * 1000003
    h = h ^ (d * p)
    h = h ^ (h >> 11)
    h = h * 0x9E3779B1
    h = h ^ (h >> 15)
    return h


@triton.jit
def _probe_kernel(xp, ep, outp, N, M, BN: tl.constexpr, BM: tl.constexpr):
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
    xm1 = tl.reshape(xm, (BN * BM,))
    xbit = xm1.to(tl.uint64, bitcast=True)
    xh = _h64(xm1)
    k = 0
    while k < M:
        ebit = tl.load(ep + k).to(tl.uint64, bitcast=True)
        eh = _h64(tl.load(ep + k))
        hit = tl.max(((xh == eh) & (xbit == ebit) & (k < M)).to(tl.int1), 0)
        if hit:
            tl.atomic_or(outp, tl.full((), True, tl.int1))
        k = k + 1


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        xp = x.contiguous()
        ep = elements.contiguous()
        outp = torch.zeros((1,), dtype=torch.bool, device=xp.device)
        xsh = xp.shape
        N = int(xsh[0]) if len(xsh) > 0 else 1
        M = int(xsh[1]) if len(xsh) > 1 else 1
        if N == 0 or M == 0:
            return outp[0]
        BN = 16
        BM = 32
        nblk = triton.cdiv(N, BN)
        _probe_kernel[(nblk,)](xp, ep, outp, N, M, BN=BN, BM=BM)
        return outp[0]
