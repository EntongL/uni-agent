import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ls_topk_kernel(
    X,
    OUT,
    B,
    C,
    HW,
    K,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)          # over B * HW
    hw = pid % HW
    b = pid // HW

    c = tl.arange(0, BLOCK_C)
    c_mask = c < C
    # address for (b, c, hw)
    xptr = X + (b * C + c) * HW + hw
    xs = tl.load(xptr, mask=c_mask, other=float("-inf"))

    # log softmax over c
    m = tl.max(xs, 0)
    e = tl.exp(xs - m)
    s = tl.sum(e, 0)
    logsumexp = m + tl.log(s)
    ls = xs - logsumexp  # log softmax values (BLOCK_C,)

    # top-K of ls, sorted descending, into OUT (b, k, hw)
    picked = tl.zeros((BLOCK_C,), dtype=tl.int32)
    for kk in tl.range(0, K):
        cand = tl.where(picked == 0, ls, float("-inf"))
        mx = tl.max(cand, 0)
        is_max = (cand == mx) & (picked == 0)
        first_idx = tl.min(tl.where(is_max, c, BLOCK_C), 0)
        optr = OUT + (b * K + kk) * HW + hw
        tl.store(optr, mx)
        picked = tl.where(c == first_idx, picked + 1, picked)


def _next_pow2_ge(v):
    # smallest power of two >= v, v >= 1, without python max()/min()
    n = 1
    while n < v:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        K = self.k
        out = torch.empty((B, K, H, W), device=x.device, dtype=x.dtype)
        BLOCK_C = _next_pow2_ge(C)
        grid = (B * HW,)
        _ls_topk_kernel[grid](
            x, out,
            B, C, HW, K,
            BLOCK_C,
        )
        return out
