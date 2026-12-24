import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_argsort_kernel(x_ptr, thr, out_ptr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    v = tl.load(x_ptr + row * BLOCK + offs).to(tl.float32)
    V2 = tl.reshape(v, (1, BLOCK))

    # out[t] = the (unique) column c holding the t-th smallest element of the
    # row (stable ascending argsort).  For a fixed column c the set
    # S(c) = {j : v_j < v_c} U {j < c : v_j == v_c} is the prefix of sorted
    # order that precedes c, so c's rank = min_{j in S(c)} t_j.  With
    #   t_j = #{i: v_i <= v_j} + #{i <= j: v_i >= v_j} - 1,
    # t_j < c  <=>  j in S(c).  Hence  c = min_{j: t_j < c} j.  c is int32
    # throughout (ties break on the smaller index, exact in 32 bits).
    p = offs.to(tl.int32)
    P2 = tl.reshape(p, (1, BLOCK))
    le = (V2[None, :] <= V2[:, None]).to(tl.int32)          # v_i <= v_j
    ge = (V2[None, :] >= V2[:, None]).to(tl.int32)          # v_i >= v_j
    leq = (P2[None, :] <= P2[:, None]).to(tl.int32)         # i <= j
    gtp = (P2[None, :] > P2[:, None]).to(tl.int32)          # i >  j
    cnt_le = tl.reshape(tl.sum(le, 1), (BLOCK,))            # (BLOCK,)
    cnt_ge = tl.reshape(tl.sum(ge * leq, 1), (BLOCK,))      # (BLOCK,)
    t = cnt_le + cnt_ge - 1
    cond = (t < p).to(tl.int32)                             # 1 iff column c in S
    c = cond * p
    m0 = tl.min(c, 0)
    c = tl.where(c == 0, tl.full((BLOCK,), 2147483647, tl.int32), c)
    m1 = tl.min(c, 0)
    sel = tl.minimum(m0, m1)
    pos = tl.where(cond == 1, p, tl.full((BLOCK,), 2147483647, tl.int32))
    rm = tl.zeros((BLOCK,), tl.int32)
    rm = tl.minimum(rm, pos)
    eq = (pos == offs).to(tl.int32)
    strict = (pos < rm).to(tl.int32)
    base = (eq - strict).to(tl.int32)                       # base[t] = c
    mask_bit = ((v >= thr).to(tl.int32) << 15)
    out = base + mask_bit
    tl.store(out_ptr + row * BLOCK + offs, out.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[-1]
        B = x.numel() // N
        idx = torch.empty((B, N), dtype=torch.int64, device=x.device)
        _ge_argsort_kernel[(B,)](x, self.threshold, idx, BLOCK=N)
        base = idx & 0x7FFF
        mask = (idx >> 15) != 0
        return mask, base
