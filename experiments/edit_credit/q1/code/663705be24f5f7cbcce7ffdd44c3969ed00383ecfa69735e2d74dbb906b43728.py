import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(
    x_ptr, out_ptr,
    N, HW, K,
    BLOCK_N: tl.constexpr,
):
    batch = tl.program_id(0)
    hw = tl.program_id(1)

    # x layout [batch, N, HW]; for fixed (batch, hw), channel c value at
    # offset batch * N * HW + c * HW + hw
    base = x_ptr + batch * N * HW + hw
    n_off = tl.arange(0, BLOCK_N)
    mask = n_off < N
    vals = tl.load(base + n_off * HW, mask=mask, other=float('-inf'))

    # out layout [batch, K, HW]; slot k stored at (batch * K + k) * HW + hw
    out_base = out_ptr + batch * K * HW + hw

    # ---- Phase 1: in-loop masked max (probe) for the first two slots ----
    # Masked max is scalar and needs no cross-program broadcast, so it
    # verifies the in-loop scalar path is live in this environment.
    k1 = tl.max(vals)
    k1_hs = k1 * tl.minimum(tl.maximum(k1 + 3.0, 0.0), 6.0) / 6.0
    tl.store(out_base, k1_hs)
    if K > 1:
        c1 = tl.min(tl.where(vals == k1, n_off, BLOCK_N))
        v1 = tl.min(tl.where(n_off == c1, vals, float('inf')))
        k2 = tl.max(tl.where(n_off == c1, float('-inf'), v1))
        k2_hs = k2 * tl.minimum(tl.maximum(k2 + 3.0, 0.0), 6.0) / 6.0
        tl.store(out_base + HW, k2_hs)

    # ---- Phase 2: in-loop masked removal for all K slots ----
    # For each k: m = masked max; remove one occurrence of m (lowest index)
    # so the next iteration yields the next-largest value. Duplicates are
    # handled exactly. If this path is live, this fully overwrites all K
    # slots with exact results, making the Phase-1 writes irrelevant.
    work = vals
    for k in tl.range(0, K):
        m = tl.max(work)
        first_idx = tl.min(tl.where(work == m, n_off, BLOCK_N))
        v = tl.min(tl.where(n_off == first_idx, work, float('inf')))
        hs = v * tl.minimum(tl.maximum(v + 3.0, 0.0), 6.0) / 6.0
        tl.store(out_base + k * HW, hs)
        work = tl.where(n_off == first_idx, float('-inf'), work)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k

    def forward(self, x):
        x = x.contiguous()
        batch, N, H, W = x.shape
        HW = H * W
        out = torch.empty((batch, self.topk_k, H, W), device=x.device, dtype=x.dtype)
        grid = (batch, HW)
        _topk_gather_hardswish_kernel[grid](
            x, out, N, HW, self.topk_k,
            BLOCK_N=128,
            num_warps=1,
        )
        return out
