import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_pool1d_fused(x_ptr, out_ptr, C, L, LO,
                        STRIDE, PL, EPS,
                        KSC: tl.constexpr, BLK: tl.constexpr):
    NTL = tl.cdiv(LO, BLK)
    pid = tl.program_id(0)
    bc = pid // NTL
    lt = pid % NTL
    c = bc % C
    b = bc // C

    l = lt * BLK + tl.arange(0, BLK)
    lm = l < LO

    base = (b * C + c) * L
    acc = tl.zeros((BLK,), tl.float32)
    den = tl.zeros((BLK,), tl.float32)
    for k in tl.static_range(KSC):
        inl = l * STRIDE + k - PL
        num_m = lm & (inl >= 0) & (inl < L)
        den_m = lm & (inl >= -PL) & (inl < L + PL)
        inl_c = tl.where(num_m, inl, 0)
        xv = tl.load(x_ptr + base + inl_c, mask=num_m, other=0.0)
        rv = tl.math.rsqrt(tl.abs(xv) + EPS)
        acc += tl.where(num_m, rv, 0.0)
        den += den_m.to(tl.float32)
    res = acc / den
    res = tl.where(lm, res, 0.0)
    tl.store(out_ptr + (b * C + c) * LO + l, res, mask=lm)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 0):
        super().__init__()
        self.KSC = int(kernel_size)
        self.ST = int(stride)
        self.PL = int(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        if x.dim() == 2:
            x = x.unsqueeze(0)
        B, C, L = x.shape
        KSC = self.KSC
        ST = self.ST
        PL = self.PL
        LO = (L + 2 * PL - KSC) // ST + 1
        dev = x.device

        out = torch.empty((B, C, LO), dtype=x.dtype, device=dev)
        BLK = 128
        NTL = triton.cdiv(LO, BLK)
        _rsqrt_pool1d_fused[(B * C * NTL,)](
            x, out, C, L, LO, ST, PL, 1e-5, KSC=KSC, BLK=BLK,
        )
        return out
