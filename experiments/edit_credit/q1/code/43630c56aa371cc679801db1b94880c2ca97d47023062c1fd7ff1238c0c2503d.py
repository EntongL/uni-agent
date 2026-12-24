import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_bitonic_kernel(
    X,
    OUT,
    M,          # rows (num programs along axis 0)
    N,          # feature size, power of two
):
    pid = tl.program_id(0)

    offs = tl.arange(0, N)
    x = tl.load(X + pid * N + offs)
    idx = offs.to(tl.float32)

    NEG_INF = -3.4028234663852886e38
    POS_INF = 3.4028234663852886e38
    neg_idx = idx * -1.0

    # ---- bitonic sort of the (value, original_index) pairs, ascending ----
    k = 2
    while k <= N:
        j = k >> 1
        i = j
        while i > 0:
            i >>= 1
            mask = (offs & (k >> 1)) == 0
            swap = (offs & j) != 0

            x_a = x
            idx_a = idx
            x_b = tl.where(mask, NEG_INF, POS_INF)
            idx_b = tl.where(mask, neg_idx, POS_INF)

            if swap:
                x_lo = x_a
                idx_lo = idx_a
                x_hi = x_b
                idx_hi = idx_b
            else:
                x_lo = x_b
                idx_lo = idx_b
                x_hi = x_a
                idx_hi = idx_a

            # ascending: lo <= hi  (stable: tie broken by original index)
            lt = (x_lo < x_hi) | ((x_lo == x_hi) & (idx_lo < idx_hi))
            x = tl.where(lt, x_lo, x_hi)
            idx = tl.where(lt, idx_lo, idx_hi)
        k *= 2

    tl.store(OUT + pid * N + offs, idx.to(tl.int64))


@triton.jit
def _ge_mask_kernel(
    X,
    OUT,
    threshold,
    total,
):
    pid = tl.program_id(0)
    offs = pid * 256 + tl.arange(0, 256)
    m = offs < total
    x = tl.load(X + offs, mask=m)
    r = (x >= threshold) & m
    tl.store(OUT + offs, r, mask=m)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        mask = torch.empty((M, N), device=x.device, dtype=torch.bool)
        sorted_indices = torch.empty((M, N), device=x.device, dtype=torch.int64)

        _argsort_bitonic_kernel[(M,)](
            x, sorted_indices, M, N
        )

        total = M * N
        grid = (triton.cdiv(total, 256),)
        _ge_mask_kernel[grid](
            x, mask, float(self.threshold), total
        )

        return mask, sorted_indices
