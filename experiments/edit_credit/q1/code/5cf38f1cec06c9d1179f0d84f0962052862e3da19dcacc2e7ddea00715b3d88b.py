import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_rsqrt_scalar(out_ptr, inp_ptr, B, C, L, OL, k, s, p):
    b = tl.program_id(0)
    c = tl.program_id(1)
    j = tl.program_id(2)
    obase = b * C * OL + c * OL + j
    inb = (b * C + c) * L
    i0 = j * s - p
    num = 0.0
    den = 0.0
    for i in tl.range(0, k):
        ii = i0 + i
        inm = (ii >= 0) & (ii < L)
        vv = tl.load(inp_ptr + inb + ii, mask=inm, other=0.0)
        rv = tl.rsqrt(tl.abs(vv) + 1e-5)
        num += rv
        den += inm.to(tl.float32)
    tl.store(out_ptr + obase, num / den)


@triton.jit
def _avgpool1d_rsqrt_vec(out_ptr, inp_ptr, B, C, L, OL, k, s, p, KPAD):
    b = tl.program_id(0)
    c = tl.program_id(1)
    j = tl.program_id(2)
    obase = b * C * OL + c * OL + j
    inb = (b * C + c) * L
    i0 = j * s - p
    KPADc: tl.constexpr = KPAD
    tvec = tl.arange(0, KPADc)
    ii = i0 + tvec
    inm = (ii >= 0) & (ii < L) & (tvec < k)
    vv = tl.load(inp_ptr + inb + ii, mask=inm, other=0.0)
    rv = tl.rsqrt(tl.abs(vv) + 1e-5)
    rv = tl.where(inm, rv, 0.0)
    den = tl.sum(tl.where(inm, 1.0, 0.0), 0)
    num = tl.sum(rv, 0)
    tl.store(out_ptr + obase, num / den)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 1):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, L = x.shape
        k = self.kernel_size
        s = self.stride
        p = self.padding
        OL = (L + 2 * p - k) // s + 1
        o = torch.empty((B, C, OL), dtype=x.dtype, device=x.device)
        if 1 <= k <= 128:
            kp = 1
            while kp < k:
                kp = kp * 2
            _avgpool1d_rsqrt_vec[(B, C, OL)](o, x, B, C, L, OL, k, s, p, kp)
        else:
            _avgpool1d_rsqrt_scalar[(B, C, OL)](o, x, B, C, L, OL, k, s, p)
        return o
