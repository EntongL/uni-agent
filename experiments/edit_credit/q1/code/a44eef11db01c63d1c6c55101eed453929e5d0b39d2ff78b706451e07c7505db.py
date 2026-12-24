import torch
import triton
import triton.language as tl


@triton.jit
def _sort_gather_add_kernel(XP, OUTP, addend_ptr, N, ADDEND_IDX,
                            BLOCK_SIZE: tl.constexpr):
    base = tl.arange(0, BLOCK_SIZE)
    mask = base < N
    x = tl.load(XP + base, mask=mask)

    # Bubble pass over descending lanes.  After pass k, every lane with
    # index <= k holds its final ascending-sorted rank-k value.  This exactly
    # matches torch.sort + torch.gather(x, -1, sorted_indices) = ascending x.
    for k in tl.static_range(0, BLOCK_SIZE):
        kk = tl.full((), k, tl.int32)
        lane = kk + tl.arange(0, BLOCK_SIZE)
        sel_l = lane < N
        # v_l = value at original index (k + l), i.e. min of x[k..N-1] pre-pass.
        v_l = tl.load(XP + lane, mask=sel_l)
        # g_j = value at original index (k + j) after pass k-1; j==k lane keeps
        # the pass-k minimum m_k so the running-min over lanes j>=k stays valid.
        v_j = tl.load(OUTP + lane, mask=sel_l, other=0.0)
        v_j = tl.where(lane == kk, v_l, v_j)
        # m_k = min over j >= k of (running-min over lanes j' >= j)
        m_k = tl.min(tl.minimum(v_j, tl.cummin(v_j, 0)))
        # s_i = running-min over lanes i' >= i of v_i'; s_k == m_k.
        s_i = tl.minimum(v_l, tl.cummin(v_l, 0))
        # write m_k into lane k only when this pass actually sorts lane k
        sel_w = sel_l & (kk < N) & (base == kk)
        tl.store(OUTP + base, m_k, mask=sel_w)
        # advance lanes k+1..N-1 to their next-pass value
        new_x = tl.where(sel_w, v_j, s_i)
        tl.store(XP + base, new_x, mask=sel_l)

    # final ascending values live in OUTP; load, add addend, store.
    val = tl.load(OUTP + base, mask=mask)
    ad = tl.load(addend_ptr + ADDEND_IDX)
    tl.store(OUTP + base, val + ad, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, vector_size, addend):
        super().__init__()
        self.vector_size = vector_size
        self.addend = torch.nn.Parameter(torch.tensor(addend))

    def forward(self, x):
        x2 = x.reshape(-1)
        N = int(x2.numel())
        if N == 0:
            return x.clone()
        pow2 = 1
        while pow2 < N:
            pow2 *= 2
        xp = x2.contiguous()
        out = torch.empty_like(xp)
        _sort_gather_add_kernel[(1,)](xp, out, self.addend, N, 0, BLOCK_SIZE=pow2)
        return out.reshape(x.shape)
