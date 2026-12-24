import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_rsqrt_vec(
    o, inp, B, C, OL, L, k, s, p, KPAD,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    j = tl.program_id(2)
    base = b * C + c
    inb = base * L
    ob = base * OL
    i0 = j * s - p
    ti = tl.arange(0, KPAD)
    ii = i0 + ti
    rmask = (ii >= 0) & (ii < L) & (ti < k)
    rv = tl.load(inp + inb + ii, mask=rmask, other=0.0)
    rr = tl.rsqrt(tl.abs(rv) + 1e-5)
    acc = tl.sum(rr, 0) / (k - p)
    tl.store(o + ob + j, acc)


@triton.jit
def _avgpool1d_rsqrt_gen(
    o, inp, B, C, OL, L, k, s, p,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    j = tl.program_id(2)
    base = b * C + c
    inb = base * L
    ob = base * OL
    i0 = j * s - p
    acc = 0.0
    for i in tl.range(0, k):
        ii = i0 + i
        vv = tl.load(inp + inb + ii, mask=(ii >= 0) & (ii < L), other=0.0)
        acc += tl.rsqrt(tl.abs(vv) + 1e-5)
    acc = acc / (k - p)
    tl.store(o + ob + j, acc)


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
        if (1 <= k <= 128) and (s == 2) and (p == 1):
            KP = 1
            while KP < k:
                KP *= 2
            _avgpool1d_rsqrt_vec[(B, C, OL)](o, x, B, C, OL, L, k, s, p, KP)
        else:
            _avgpool1d_rsqrt_gen[(B, C, OL)](o, x, B, C, OL, L, k, s, p)
        return o
