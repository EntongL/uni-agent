import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rank_kernel(x_ptr, thr, mask_ptr, rank_ptr, NB, LOG: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * NB
    i = tl.arange(0, BLOCK_SIZE)
    msk = i < NB
    xv = tl.load(x_ptr + base + i, mask=msk, other=float('-inf'))
    tl.store(mask_ptr + base + i, xv >= thr, mask=msk)
    xb = xv.to(tl.uint32, bitcast=True)
    k = tl.where(xb & 0x80000000, (xb ^ 0xFFFFFFFF).to(tl.float32), xb.to(tl.float32))
    # exact stable rank via segmented binary search over contiguous segment [0..i]
    lo = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    hi = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for _ in tl.static_range(0, LOG):
        mid = (lo + hi) // 2
        lo = tl.where(k[mid] < k, mid + 1, lo)
        hi = tl.where(k[mid] >= k, mid, hi)
    less = lo
    eq = tl.where(k[lo - 1] < k, 0, (i - lo) + 1)
    rank = tl.where(msk, less + eq, 0)
    tl.store(rank_ptr + base + i, rank, mask=msk)


@triton.jit
def _scatter_kernel(x_ptr, rank_ptr, out_ptr, NB, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * NB
    i = tl.arange(0, BLOCK_SIZE)
    msk = i < NB
    xv = tl.load(x_ptr + base + i, mask=msk, other=float('-inf'))
    r = tl.load(rank_ptr + base + i, mask=msk, other=0)
    xb = xv.to(tl.uint32, bitcast=True)
    k = tl.where(xb & 0x80000000, (xb ^ 0xFFFFFFFF).to(tl.float32), xb.to(tl.float32))
    # scatter: pos j (in-order) = original index i with k_i == k_j and rank_i == j
    pos = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for j in tl.static_range(0, NB):
        k_j = tl.sum(tl.where(i == j, k, 0.0), axis=0)
        match = (k == k_j) & (r == j)
        pos = tl.where(match, i, pos)
    tl.store(out_ptr + base + i, pos.to(out_ptr.dtype.element_ty), mask=msk)


def _ge_argsort(x, threshold):
    rows, cols = x.shape[-2], x.shape[-1]
    xflat = x.reshape(-1, cols)
    NB = cols
    mask = torch.empty(xflat.shape, dtype=torch.bool, device=x.device)
    rank = torch.empty(xflat.shape, dtype=torch.int32, device=x.device)
    out = torch.empty(xflat.shape, dtype=torch.int64, device=x.device)
    BS = triton.next_power_of_2(NB)
    nw = 1
    while BS // nw > 256:
        nw *= 2
    LOG = (NB - 1).bit_length()
    _rank_kernel[(xflat.shape[0],)](xflat, threshold, mask, rank, NB, LOG, BS, num_warps=nw)
    _scatter_kernel[(xflat.shape[0],)](xflat, rank, out, NB, BS, num_warps=nw)
    return mask.reshape(x.shape), out.reshape(x.shape)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        return _ge_argsort(x, self.threshold)
