import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(X, OUT_VAL, OUT_IDX,
                      K, N, MIN_VAL, MAX_VAL,
                      BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N

    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)
    k_mask = offs_k < K

    # current best top-K values and their original column indices (unsorted)
    best = tl.full((BLOCK_K,), float('-inf'), dtype=X.dtype.element_ty)
    best_idx = tl.zeros((BLOCK_K,), dtype=tl.int32)

    for start in tl.range(0, N, BLOCK_N):
        cols = start + offs_n
        m = cols < N
        vals = tl.load(base + cols, mask=m, other=float('-inf'))

        # rank of each candidate = number of selected best strictly greater
        greater = (best[None, :] > vals[:, None]).to(tl.int32)
        rank = tl.sum(greater, axis=1)          # (BLOCK_N,)
        # keep the candidate with the smallest column index for each rank
        keep = (rank < K) & m & (vals > float('-inf'))
        rank_safe = tl.where(keep, rank, K)
        neg_col = tl.where(keep, -cols, 0)
        best_negcol = tl.max(neg_col, axis=0)   # (BLOCK_K,)  (largest = smallest col)
        keep_negcol = tl.where(keep, -cols, 0)
        # pick the value of the kept candidate for each rank
        pick_mask = (rank_safe[None, :] == offs_k[:, None]) & keep[None, :]
        cand_val = tl.max(tl.where(pick_mask, vals[None, :], float('-inf')), axis=1)
        cand_negcol = tl.max(tl.where(pick_mask, -cols[None, :], 0), axis=1)
        has = tl.max(pick_mask.to(tl.int32), axis=1)

        best = tl.where((offs_k < K) & (has == 1), cand_val, best)
        best_idx = tl.where((offs_k < K) & (has == 1), -cand_negcol, best_idx)

    # stable selection sort of the top-K (desc by value, asc by index)
    ar = tl.arange(0, BLOCK_K)
    for i in tl.static_range(BLOCK_K - 1):
        for j in tl.static_range(i + 1, BLOCK_K):
            gi = tl.sum(tl.where(ar == i, 1, 0))
            # value swap
            swap = best[j] > best[i]
            # tie: smaller index first
            swap = tl.where(swap, 1, 0)
            tie = (best[j] == best[i]) & (best_idx[j] < best_idx[i])
            swap = swap | tie.to(tl.int32)
            # swap values at i,j
            vi = tl.sum(tl.where(ar == i, best, 0.0))
            vj = tl.sum(tl.where(ar == j, best, 0.0))
            ii = tl.sum(tl.where(ar == i, best_idx, 0))
            ij = tl.sum(tl.where(ar == j, best_idx, 0))
            best = tl.where(ar == i, tl.where(swap == 1, vj, vi), best)
            best = tl.where(ar == j, tl.where(swap == 1, vi, vj), best)
            best_idx = tl.where(ar == i, tl.where(swap == 1, ij, ii), best_idx)
            best_idx = tl.where(ar == j, tl.where(swap == 1, ii, ij), best_idx)

    outv = tl.minimum(tl.maximum(best, MIN_VAL), MAX_VAL)
    tl.store(OUT_VAL + row * K + offs_k, outv, mask=k_mask)
    tl.store(OUT_IDX + row * K + offs_k, best_idx.to(OUT_IDX.dtype.element_ty), mask=k_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super(ModelNew, self).__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        x = x.contiguous()
        R, N = x.shape
        K = self.k
        out_val = torch.empty((R, K), dtype=x.dtype, device=x.device)
        out_idx = torch.empty((R, K), dtype=torch.int64, device=x.device)

        BLOCK_K = triton.next_power_of_2(K)
        BLOCK_N = triton.next_power_of_2(N)

        _topk_clip_kernel[(R,)](
            x, out_val, out_idx,
            K, N, self.min_val, self.max_val,
            BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N,
        )
        return out_val, out_idx
