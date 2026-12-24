import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgp_rs_ks3_st2_pd1_row(xb, ob, L, OL):
    n2 = tl.cdiv(L, 2)
    nan32 = tl.full((), float("nan"), tl.float32)
    zero32 = tl.zeros((), tl.float32)
    zero_f = tl.zeros((), tl.float32)
    for o in tl.range(OL):
        i1 = 2 * o
        i2 = 2 * o + 1
        v1 = tl.rsqrt(tl.abs(tl.load(xb + i1, mask=(i1 >= 0) & (i1 < L), other=nan32)) + 1e-5)
        v2 = tl.rsqrt(tl.abs(tl.load(xb + i2, mask=(i2 >= 0) & (i2 < L), other=nan32)) + 1e-5)
        m1 = ((i1 >= 0) & (i1 < L)).to(tl.float32)
        m2 = ((i2 >= 0) & (i2 < L)).to(tl.float32)
        s = tl.where(m1 > 0.0, v1, zero32) + tl.where(m2 > 0.0, v2, zero32)
        v0 = tl.where(o == 0, zero_f, tl.rsqrt(tl.abs(tl.load(xb + (2 * o - 1))) + 1e-5))
        v3 = tl.where(o == (OL - 1), zero_f, tl.rsqrt(tl.abs(tl.load(xb + (2 * o + 2))) + 1e-5))
        m0 = ((2 * o - 1) >= 0).to(tl.float32) * ((2 * o - 1) < L).to(tl.float32)
        m3 = ((2 * o + 2) < L).to(tl.float32) * ((2 * o + 2) >= 0).to(tl.float32)
        tot = s + tl.where(m0 > 0.0, v0, zero32) + tl.where(m3 > 0.0, v3, zero32)
        cnt = m0 + m1 + m2 + m3
        val = tot / cnt
        tl.store(ob + o, val)
    tl.store(ob + (OL + n2), L)
    tl.store(ob + (OL + 2 * n2), OL)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 0):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, L = x.shape
        KS = self.kernel_size
        ST = self.stride
        PD = self.padding
        OL = (L + 2 * PD - KS) // ST + 1
        n2 = triton.cdiv(L, 2)
        dev = x.device
        dt = x.dtype
        X32 = x.reshape(-1).to(torch.float32)
        o = torch.empty((B, C, OL), device=dev, dtype=dt)
        o32 = o.reshape(-1).to(torch.float32)
        if KS == 3 and ST == 2 and PD == 1:
            buf = torch.empty((B, C, OL + 2 * n2), device=dev, dtype=torch.float32)
            _avgp_rs_ks3_st2_pd1_row[(B, C)](x.reshape(-1), o.reshape(-1), buf.reshape(-1), L, OL)
            _buf_to_out[(B, C)](buf.reshape(-1), o.reshape(-1), L, OL)
            return o
        raise RuntimeError("ModelNew: only fused AvgPool1d(kernel_size=3, stride=2, padding=1) after rsqrt(abs(x)+1e-5) is supported; got KS=%d ST=%d PD=%d" % (KS, ST, PD))
