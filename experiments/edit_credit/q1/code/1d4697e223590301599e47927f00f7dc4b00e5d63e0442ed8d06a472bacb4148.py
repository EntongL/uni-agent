import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(
    X, OUT,
    H, W, K,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    j = tl.program_id(1)

    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_H)

    base = X + pid * W * H

    # current top-K values (sorted descending), NaN-aware
    cur = tl.full((K,), float("-inf"), tl.float32)
    for w in range(W):
        ptr = base + w * H + offs_h
        mask = offs_h < H
        x = tl.load(ptr, mask=mask, other=float("-inf"))
        x = tl.where(tl.isnan(x), float("-inf"), x)
        for k in tl.static_range(K):
            curk = tl.sum(tl.where(tl.arange(0, K) == k, cur, 0.0))
            m = x > curk
            c = tl.sum(m.to(tl.int32))
            if c > 0:
                if c < K - k:
                    newc = tl.max(tl.where(m, x, float("-inf")))
                    cur = tl.where(tl.arange(0, K) == k, newc, cur)
                else:
                    # keep only the top (K-k) among the ones that beat curk
                    newc = tl.min(tl.where(m, x, float("inf")))
                    cur = tl.where(tl.arange(0, K) == k, newc, cur)

    tl.store(OUT + pid * K + j, cur)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.k = k

    def forward(self, x):
        B, W, H = x.shape
        K = self.k
        out = torch.empty((B, K), device=x.device, dtype=x.dtype)

        BLOCK_H = triton.next_power_of_2(H)
        _topk_nansum_kernel[(B, K)](x, out, H, W, K, BLOCK_H=BLOCK_H)
        return out
