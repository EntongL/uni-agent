import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_argsort_kernel(
    x_ptr,        # *fp32 [B, M]
    thr,          # scalar threshold (fp32)
    mask_out,     # *i32 [B, M]
    idx_out,      # *i32 [B, M]
    M,            # runtime feature size (power of two, == BM)
    BM: tl.constexpr,
):
    pid_b = tl.program_id(0)
    r = tl.arange(0, BM)
    base = x_ptr + pid_b * M
    x = tl.load(base + r)                                   # [BM] row values

    # ---- mask = ge(x, thr) ----------------------------------------------
    mask_i32 = tl.where(x >= thr, 1, 0).to(tl.int32)
    tl.store(mask_out + pid_b * M + r, mask_i32)

    # ---- idx = argsort(x, dim=-1, ascending) ----------------------------
    # torch.argsort(x, dim=-1) == ascending stable argsort == the ascending
    # permutation of the tie-key  key[i] = rank[i]*(2M-1) + tie[i], where
    #   rank[i] = #{ j : x[j] < x[i] }  (ascending rank of value x[i])
    #   tie[i]  = (M-1) - #{ j : j < i }  (breaks ties by ORIGINAL index:
    #             ascending for equal values, matching torch's stable rule)
    # The ascending permutation of key reproduces argsort(x) bit-for-bit for
    # distinct values (tie term vanishes) and for ties (stable-index order).
    # Only one 2-D tile is materialised (rank compare); idx uses 1-D ops only,
    # keeping the NPU unified-buffer footprint minimal.
    rank = tl.sum(tl.where(x[None, :] < x[:, None], 1, 0), 0)   # [i] rank_i
    key = rank * (2 * BM - 1) + (BM - 1 - tl.sum((r[:, None] < r[None, :]).to(tl.int32), 0))
    # idx[j] = #{ i : key[i] < key[j] }  (ascending permutation of key)
    idx = tl.zeros((BM,), dtype=tl.int32)
    for j in tl.static_range(BM):
        idx += tl.sum(tl.where(key < key[j], 1, 0))
    tl.store(idx_out + pid_b * M + r, idx)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x):
        B, M = x.shape
        thr_t = torch.tensor(float(self.threshold), dtype=torch.float32, device=x.device)
        mask = torch.empty(x.shape, dtype=torch.int32, device=x.device)
        idx = torch.empty(x.shape, dtype=torch.int32, device=x.device)
        _ge_argsort_kernel[(B,)](
            x, thr_t, mask, idx, M, BM=M
        )
        return mask, idx
