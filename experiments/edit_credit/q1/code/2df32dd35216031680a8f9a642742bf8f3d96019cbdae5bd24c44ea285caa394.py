import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rs_avg_kernel(x_ptr, w_ptr, N, EPS, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    m = offs < N
    xv = tl.load(x_ptr + offs, mask=m, other=0.0)
    rv = tl.math.rsqrt(tl.abs(xv) + EPS)
    tl.store(w_ptr + offs, rv, mask=m)


@triton.jit
def _pool_kernel(w_ptr, out_ptr, C, L, LO,
                 STRIDE, PADL, KSC: tl.constexpr, BLK: tl.constexpr):
    NTL = tl.cdiv(LO, BLK)
    pid = tl.program_id(0)
    bc = pid // NTL
    lt = pid % NTL
    c = bc % C
    b = bc // C

    l = lt * BLK + tl.arange(0, BLK)
    lm = l < LO

    acc = tl.zeros((BLK,), tl.float32)
    cnt = tl.zeros((BLK,), tl.float32)
    for k in tl.static_range(KSC):
        inl = l * STRIDE + k - PADL
        im = lm & (inl >= 0) & (inl < L)
        inl_c = tl.where(im, inl, 0)
        addr = (b * C + c) * L + inl_c
        v = tl.load(w_ptr + addr, mask=im, other=0.0)
        acc += v
        cnt += im.to(tl.float32)
    res = acc / cnt
    res = tl.where(lm, res, 0.0)
    oaddr = (b * C + c) * LO + l
    tl.store(out_ptr + oaddr, res, mask=lm)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 0):
        super().__init__()
        self.KSC = int(kernel_size)
        self.ST = int(stride)
        self.PADL = int(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous().to(torch.float32)
        if x.dim() == 2:
            x = x.unsqueeze(0)
        B, C, L = x.shape
        KSC = self.KSC
        ST = self.ST
        PL = self.PADL
        LO = (L + 2 * PL - KSC) // ST + 1
        dev = x.device

        N = B * C * L
        w = torch.empty((B, C, L), dtype=torch.float32, device=dev)
        EB = 1024
        _rs_avg_kernel[(triton.cdiv(N, EB),)](x, w, N, 1e-5, BLK=EB)

        out = torch.empty((B, C, LO), dtype=torch.float32, device=dev)
        BLK = 64
        NTL = triton.cdiv(LO, BLK)
        _pool_kernel[(B * C * NTL,)](w, out, C, L, LO, ST, PL, KSC=KSC, BLK=BLK)
        return out
