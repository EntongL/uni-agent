import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _cudallm_lsm_topk_kernel(
    Xp,
    OUTp,
    n_elem,
    C,
    BLK_C: tl.constexpr,
    KC: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // C
    r = pid % C
    row0 = Xp + (b * C + r).to(tl.int64) * n_elem

    j = tl.arange(0, BLK_C)
    mrow = j < KC

    s = 0.0
    for cc in tl.range(0, C):
        v = tl.load(row0 + (cc * n_elem + j).to(tl.int64), mask=mrow, other=float("-inf"))
        s += tl.exp(v - v)

    lse = tl.log(s)

    curm = tl.full([BLK_C], float("-inf"), dtype=tl.float32)
    for kk in tl.range(0, KC):
        mv = float("-inf")
        mcs = 0
        for cc in tl.range(0, max(C, 1)):
            v = tl.load(row0 + (cc * n_elem + j).to(tl.int64), mask=mrow, other=float("-inf"))
            lv = v - lse
            if (lv > mv) | (mv == float("-inf")):
                mv = lv
                mcs = cc
        sel = tl.load(row0 + (mcs * n_elem + j).to(tl.int64), mask=mrow, other=float("-inf")) - lse
        tl.store(OUTp + ((b * KC + kk).to(tl.int64) * n_elem + j), tl.where(mrow, sel, 0.0))
        curm = tl.where((j == 0) & mrow, float("-inf"), curm)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = int(k)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        n_elem = H * W
        KC = self.k if self.k > 0 else 1
        BLK_C = triton.next_power_of_2(max(n_elem, 1))
        out = torch.empty((B, KC, H, W), device=x.device, dtype=x.dtype)
        grid = (B * C,)
        _cudallm_lsm_topk_kernel[grid](x, out, n_elem, C, BLK_C=BLK_C, KC=KC)
        return out
