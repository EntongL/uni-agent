import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _xor_prod_kernel(
    X,
    Other,
    Out,
    K,
    S,
    M,
    R,
    BM: tl.constexpr,
    BR: tl.constexpr,
):
    # each program handles BM rows of [R, S]
    base = tl.program_id(0) * BM
    m0 = tl.arange(0, BM)
    m_off = base + m0
    m_mask = m_off < M
    xbase = X + m_off[:, None] * (K * S)

    # ---- pass A: accumulate row products of floats (bit-exact prod order) ----
    prod = tl.zeros((BM, S), dtype=tl.float32)
    for k in tl.range(0, K):
        rowptr = xbase + k * S
        r0 = tl.arange(0, BR)
        for c in tl.range(0, R, BR):
            cc = c + r0
            vals = tl.load(rowptr[:, None] + cc[None, :],
                           mask=(m_mask[:, None]) & (cc[None, :] < R), other=0.0)
            prod += vals
    pf = prod.to(tl.int64, bitcast=True)
    p = tl.bitwise_xor(pf, 0x8000000000000000)
    p = tl.where(pf < 0, -p, p)
    p = tl.abs(p)

    # ---- pass B: other, then xor + store ----
    r0 = tl.arange(0, BR)
    for c in tl.range(0, R, BR):
        cc = c + r0
        ovals = tl.load(Other + cc, mask=(cc < R), other=0).to(tl.int64)
        o = tl.bitwise_xor(ovals, 0x8000000000000000)
        o = tl.where(ovals < 0, -o, o)
        o = tl.abs(o)
        res = tl.bitwise_xor(p, o[None, :])
        resf = tl.bitwise_xor(res, 0x8000000000000000)
        resf = resf.to(tl.float32, bitcast=True)
        tl.store(Out + m_off[:, None] * S + cc[None, :], resf,
                 mask=(m_mask[:, None]) & (cc[None, :] < R))


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        B, K, R, S = x.shape
        out = torch.empty((B, 1, R, S), dtype=torch.float32, device=x.device)
        BM = 8
        BR = 64
        grid = (triton.cdiv(B, BM),)
        _xor_prod_kernel[grid](
            x, self.other, out, K, S, B, R, BM=BM, BR=BR,
        )
        return out
