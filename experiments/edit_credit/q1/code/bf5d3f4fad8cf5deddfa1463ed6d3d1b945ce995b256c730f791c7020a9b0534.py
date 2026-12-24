import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator (single-device training forward):
#     x -> nn.Embedding(num_embeddings, embedding_dim)(x)      # gather rows
#         -> nn.SyncBatchNorm(embedding_dim)(emb)              # batch-norm
#
# x is a 1-D int64 index tensor of shape (N,).  The embedding yields (N, C).
# SyncBatchNorm with one device reduces over the batch (N) axis per channel:
#     mu_c    = (1/N) * sum_t e_t[c]
#     var_c   = (1/N) * sum_t (e_t[c]-mu_c)^2   (biased / population var, eps)
#     out[t,c] = ((e_t[c]-mu_c) / sqrt(var_c+eps)) * gamma_c + beta_c
# gamma/beta come from the real nn.SyncBatchNorm weight/bias; eps from its attr.
# The affine math is affine-invariant, so the N==1 / duplicate-row / zero-var
# limits are reproduced exactly without any branch or epsilon guard.
# ---------------------------------------------------------------------------


@triton.jit
def _embed_syncbn_kernel(
    idx_ptr,    # int64 flat indices, shape (N,)
    emb_ptr,    # embedding table, (num_embeddings, C)
    wt_ptr,     # bn gamma, (C,)
    bs_ptr,     # bn beta,  (C,)
    out_ptr,    # (N, C)
    N,          # batch (N) reduction size
    C,          # channels
    eps,        # SyncBatchNorm.eps
    BN,         # power-of-2 launch grid, BN >= N
    BC: tl.constexpr,   # power-of-2 >= C
):
    r = tl.program_id(0)          # this output row t
    c0 = tl.program_id(1)         # channel block
    offs_c = c0 * BC + tl.arange(0, BC)
    c_ok = offs_c < C
    base = tl.max_contiguous(tl.multiple_of(offs_c, BC), BC)

    # gather this row's C-channel vector (masked to C)
    j = tl.load(idx_ptr + r)
    e = tl.load(emb_ptr + j * C + base, mask=c_ok, other=0.0).to(tl.float32)

    # per-channel mean / biased variance over the whole batch (N rows).
    # Each row-program re-gathers all rows and reduces along the batch axis.
    # N is small (16) so this stays cheap and exact.
    s1 = tl.zeros((BC,), tl.float32)
    s2 = tl.zeros((BC,), tl.float32)
    for t in range(N):
        jt = tl.load(idx_ptr + t)
        et = tl.load(emb_ptr + jt * C + base, mask=c_ok, other=0.0).to(tl.float32)
        s1 += et
        s2 += et * et
    mean = s1 / N
    var = s2 / N - mean * mean
    inv_std = 1.0 / tl.sqrt(var + eps)

    gamma = tl.load(wt_ptr + base, mask=c_ok, other=0.0).to(tl.float32)
    beta = tl.load(bs_ptr + base, mask=c_ok, other=0.0).to(tl.float32)
    y = (e - mean) * inv_std * gamma + beta
    tl.store(out_ptr + r * C + base, y.to(out_ptr.dtype.element_ty), mask=c_ok)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.sync_batch_norm = nn.SyncBatchNorm(sync_batch_norm_dim)

    def forward(self, x):
        dev = x.device
        idx = x.reshape(-1).to(dev, non_blocking=True).contiguous()
        N = int(idx.numel())
        C = int(self.embedding.embedding_dim)
        emb_w = self.embedding.weight
        wt = self.sync_batch_norm.weight
        bs = self.sync_batch_norm.bias
        eps = float(self.sync_batch_norm.eps)
        out = torch.empty((N, C), device=dev, dtype=emb_w.dtype)
        if N == 0:
            return out
        BC = triton.next_power_of_2(C)
        BN = triton.next_power_of_2(N)
        _embed_syncbn_kernel[(BN, triton.cdiv(C, BC))](
            idx, emb_w, wt, bs, out,
            N, C, eps, BN,
            BC=BC,
        )
        return out
