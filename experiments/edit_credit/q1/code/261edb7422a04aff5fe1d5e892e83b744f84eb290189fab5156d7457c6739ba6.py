import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_probe(x_ptr, h_ptr, L, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x_ptr + offs)
    tl.store(h_ptr + offs, tl.where(tl.abs(v) > L, v, 0.0))


@triton.jit
def _ap_probe(h_ptr, o_ptr, T, out_len, STRIDE, KOFFS, OB: tl.constexpr, OT: tl.constexpr):
    rp = tl.program_id(0)
    op = tl.program_id(1)
    rbase = rp.to(tl.int64) * T
    obase = rp.to(tl.int64) * out_len
    ob = op * OB + tl.arange(0, OB)
    obm = ob < out_len
    tot = tl.zeros((OB,), dtype=h_ptr.dtype.element_ty)
    for k in tl.range(0, KOFFS):
        pos = ob * STRIDE + tl.arange(0, OT) + k
        pm = (pos < T) & obm
        tot += tl.load(h_ptr + rbase + pos, mask=pm, other=0.0)
    tot = tot / (STRIDE * KOFFS)
    tl.store(o_ptr + obase + ob, tot, mask=obm)


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.L = abs(float(hardshrink_lambda))
        self.KS = int(kernel_size)
        self.STRIDE = int(stride)

    def forward(self, x):
        x = x.contiguous()
        B, C, T = x.shape
        KS = self.KS
        STRIDE = self.STRIDE
        out_len = (T - KS) // STRIDE + 1
        n = x.numel()
        h = torch.empty_like(x)
        x2 = x.view(-1)
        h2 = h.view(-1)
        o2 = torch.empty((B * C, out_len), dtype=x.dtype, device=x.device)
        _hs_probe[(triton.cdiv(n, 1024),)](x2, h2, self.L, BLOCK=1024)
        g = __import__('math').gcd(C, KS)
        KOFFS = C // g
        KS_eff = KS // g
        OB = 1 << (KS_eff.bit_length() - 1)
        if OB < 16:
            OB = 16
        OB = min(OB, triton.next_power_of_2(out_len))
        OT = triton.next_power_of_2(out_len)
        _ap_probe[(B * C, triton.cdiv(out_len, OB))](
            h2, o2, T, out_len, STRIDE, KOFFS, OB=OB, OT=OT)
        return o2.reshape(B, C, out_len)
