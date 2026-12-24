import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_argsort_kernel(
    x_ptr,            # *fp32 [B, M]
    thr,              # scalar threshold (fp32)
    mask_out,         # *i32 [B, M]
    idx_out,          # *i32 [B, M]
    M,                # runtime feature size (power of two, == BM)
    BM: tl.constexpr,
):
    pid_b = tl.program_id(0)
    r = tl.arange(0, BM)
    base = x_ptr + pid_b * M
    x = tl.load(base + r)                                   # [BM] row values
    xv = x[:, None]                                         # [BM,1]

    # rank[j] = # { i != j : x[i] < x[j] }  (strict), built O(M) via a loop.
    lt_acc = tl.zeros((BM,), dtype=tl.int32)
    for i in tl.static_range(BM):
        lt_acc += tl.where(x < x[i], 1, 0)
    lt_acc = lt_acc - 1                                     # remove the diagonal (x[j] < x[j] is False)
    rank = lt_acc                                           # [BM]
    n_neg = tl.sum((x < 0).to(tl.int32))                    # count of real negatives in row
    pos_neg = (x < 0).to(tl.int32)                          # [BM] 1 for the -inf pad bucket

    mask_i32 = tl.where(x >= thr, 1, 0).to(tl.int32)
    tl.store(mask_out + pid_b * M + r, mask_i32)

    # Padded ascending position for sort of [x | -inf]*(BM/2):
    #   NEG bucket j:   rank_p = rank[j] + n_neg + 1
    #   non-NEG bucket j: rank_p = rank[j] + n_neg
    # -> NEG elements occupy [n_neg, M), non-NEG occupy [0, n_neg); NEG ties keep index order.
    rank_p = rank + n_neg + pos_neg                         # [BM]
    pos = rank_p[:, None] - r                               # [BM,1]
    idx = pos + r[None, :]                                  # [j,i] = original column
    idx = tl.sum(tl.where(rank_p[:, None] == pos_neg, idx, 0), 0)  # pick unique i
    tl.store(idx_out + pid_b * M + r, idx)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x):
        B, M = x.shape
        x = x.contiguous()
        mask = torch.empty(x.shape, dtype=torch.int32, device=x.device)
        idx = torch.empty(x.shape, dtype=torch.int32, device=x.device)
        _ge_argsort_kernel[(B,)](
            x, self.threshold, mask, idx, M, BM=M
        )
        return mask, idx
