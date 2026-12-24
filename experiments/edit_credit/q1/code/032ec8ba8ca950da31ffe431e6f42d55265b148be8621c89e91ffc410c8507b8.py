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

    # ---- idx = stable argsort(x, dim=-1, ascending) ---------------------
    # Stable ascending rank:
    #   p[j] = (number of earlier columns i<j with x[i]==x[j])
    #        + (number of ALL columns i with x[i] < x[j])
    # and   argsort[j] = number of i with p[i] < p[j]  (p is a permutation).
    # For distinct values (randn) the tie term vanishes and this reduces to a
    # pure rank matrix.  Both terms are built with broadcasted 2-D ops only
    # (no tensor element-indexing, which Triton rejects for constexpr indices).

    # strict_less[j] = sum_i (x[i] < x[j])   via [i, j] broadcast, sum over i
    strict_less = tl.sum(tl.where(x[None, :] < x[:, None], 1, 0), 0)   # [BM] int32

    # tie_prefix[j] = sum_{i<j} (x[i] == x[j])  via int32 identity mask +
    # exclusive prefix-sum over columns.  int32 identity -> [BM,BM] int32.
    eq = tl.where(x[None, :] == x[:, None], 1, 0).to(tl.int32)         # [i, j]
    idm = (r[:, None] == r[None, :]).to(tl.int32)                       # [i, j] i==j
    tie_prefix = tl.sum(eq * idm, 0)                                    # [j] sum over i
    tie_prefix = tl.cumsum(tie_prefix, 0) - tie_prefix                  # exclusive

    p = tie_prefix + strict_less                                        # [BM] int32

    # argsort[j] = number of i with p[i] < p[j]
    idx = tl.sum(tl.where(p[None, :] < p[:, None], 1, 0), 0).to(tl.int32)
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
