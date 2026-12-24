import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_pass1(Xp, Zp, MP, SP,
                        HW, CH, NC,
                        BLOCK_HW: tl.constexpr):
    cid = tl.program_id(0)
    row = tl.program_id(1)
    base = row * HW
    off = base + cid * CH + tl.arange(0, BLOCK_HW)
    m = off < HW
    x = tl.load(Xp + off, mask=m, other=float("-inf"))
    y = tl.sigmoid(2.0 * x) * 2.0 - 1.0          # tanh(x)
    mc = tl.max(y, 0)
    z = tl.exp(y - mc)
    sc = tl.sum(z, 0)
    tl.store(Zp + (row * NC + cid) * CH + tl.arange(0, BLOCK_HW), z, mask=m)
    tl.store(MP + row * NC + cid, mc)
    tl.store(SP + row * NC + cid, sc)


@triton.jit
def _tanh_softmax_merge(Zp, Yp, MP, SP,
                        HW, CH, NC,
                        BLOCK_HW: tl.constexpr, NC_POW2: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, NC_POW2)
    cj = tl.load(MP + row * NC + j, mask=j < NC, other=float("-inf"))
    sj = tl.load(SP + row * NC + j, mask=j < NC, other=0.0)
    mrow = tl.max(cj, 0)
    denom = tl.sum(sj * tl.exp(cj - mrow), 0)
    inv = 1.0 / denom

    base = row * HW
    for k in range(0, HW, BLOCK_HW):
        off = base + k + tl.arange(0, BLOCK_HW)
        m = off < HW
        cid = off // CH
        z = tl.load(Zp + (row * NC + cid) * CH + (off % CH), mask=m, other=0.0)
        out = z * tl.exp(cj - mrow) * inv
        tl.store(Yp + off, out, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        R = N * C
        CH = 16384
        NC = triton.cdiv(HW, CH)
        NC_POW2 = triton.next_power_of_2(NC)
        out = torch.empty_like(x)
        Z = torch.empty(R, NC, CH, dtype=torch.float32, device=x.device)
        M = torch.empty(R, NC, dtype=torch.float32, device=x.device)
        S = torch.empty_like(M)
        _tanh_softmax_pass1[(NC, R)](x, Z, M, S, HW, CH, NC, BLOCK_HW=CH)
        _tanh_softmax_merge[(R,)](Z, out, M, S, HW, CH, NC,
                                  BLOCK_HW=1024, NC_POW2=NC_POW2)
        return out
