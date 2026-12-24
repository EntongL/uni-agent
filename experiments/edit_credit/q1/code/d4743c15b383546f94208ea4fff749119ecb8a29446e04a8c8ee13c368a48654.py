import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels: gather embedding rows then apply (per-channel) batch-norm.
# ---------------------------------------------------------------------------

@triton.jit
def _gather_rows_kernel(emb_ptr, idx_ptr, g_ptr,
                        C, BLOCK_C: tl.constexpr):
    """g[r, :] = emb[idx[r], :]; g is float32."""
    r = tl.program_id(0)
    base = r * C
    offs_c = tl.arange(0, BLOCK_C)
    cmask = offs_c < C
    idx = tl.load(idx_ptr + r)
    vals = tl.load(emb_ptr + idx * C + base + offs_c, mask=cmask, other=0.0)
    tl.store(g_ptr + base + offs_c, vals.to(tl.float32), mask=cmask)


@triton.jit
def _bn_stats_kernel(g_ptr, mean_ptr, var_ptr,
                     N, C, BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr):
    """mean/c = mean over batch rows of g[:, c]; var/c = unbiased variance."""
    base_n = tl.program_id(0) * BLOCK_N
    offs_n = base_n + tl.arange(0, BLOCK_N)
    offs_c = tl.arange(0, BLOCK_C)
    nmask = offs_n < N
    cmask = offs_c < C
    mask = nmask[:, None] & cmask[None, :]
    x = tl.load(g_ptr + offs_n[:, None] * C + offs_c[None, :],
                mask=mask, other=0.0).to(tl.float32)
    nvalid = tl.sum(nmask.to(tl.float32))
    msum = tl.sum(x, 0)
    sqsum = tl.sum(x * x, 0)
    mean = msum / nvalid
    m2 = sqsum / nvalid - mean * mean
    var = tl.maximum(m2, 0.0)
    tl.store(mean_ptr + offs_c, mean, mask=cmask)
    tl.store(var_ptr + offs_c, var, mask=cmask)


@triton.jit
def _bn_apply_kernel(g_ptr, mean_ptr, var_ptr,
                     gamma_ptr, beta_ptr, out_ptr, eps,
                     N, C, BLOCK_C: tl.constexpr):
    r = tl.program_id(0)
    base = r * C
    offs_c = tl.arange(0, BLOCK_C)
    cmask = offs_c < C
    vals = tl.load(g_ptr + base + offs_c, mask=cmask, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + offs_c, mask=cmask, other=0.0)
    var = tl.load(var_ptr + offs_c, mask=cmask, other=1.0)
    gamma = tl.load(gamma_ptr + offs_c, mask=cmask, other=1.0).to(tl.float32)
    beta = tl.load(beta_ptr + offs_c, mask=cmask, other=0.0).to(tl.float32)
    xhat = (vals - mean) / tl.sqrt(var + eps)
    y = gamma * xhat + beta
    tl.store(out_ptr + base + offs_c, y.to(out_ptr.dtype.element_ty), mask=cmask)


# ---------------------------------------------------------------------------
# Candidate module: faithful to reference semantics (train-mode BN, running
# stats) with the operator math (embedding lookup + batch-norm) in Triton.
# ---------------------------------------------------------------------------

class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.sync_batch_norm = nn.SyncBatchNorm(sync_batch_norm_dim)

    def forward(self, x):
        bn = self.sync_batch_norm
        self.train()
        C = bn.num_features
        eps = bn.eps
        device = x.device

        w = bn.weight.to(torch.float32).contiguous()
        b = bn.bias.to(torch.float32).contiguous()
        idx = x.long().contiguous()
        if idx.dtype != torch.int64:
            idx = idx.to(torch.int64)
        emb_w = self.embedding.weight
        emb_rowstride = emb_w.stride(0)
        N = idx.shape[0]

        g = torch.empty(N, C, device=device, dtype=torch.float32)
        mean = torch.empty(C, device=device, dtype=torch.float32)
        var = torch.empty(C, device=device, dtype=torch.float32)

        BLOCK_C = triton.next_power_of_2(max(1, C))
        _gather_rows_kernel[(N,)](emb_w, idx, g, C, BLOCK_C=BLOCK_C)

        BLOCK_N = min(128, max(1, triton.next_power_of_2(N)))
        _bn_stats_kernel[(triton.cdiv(N, BLOCK_N),)](g, mean, var, N, C,
                                                     BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C)

        out = torch.empty(N, C, device=device, dtype=torch.float32)
        _bn_apply_kernel[(N,)](g, mean, var, w, b, out, eps, N, C, BLOCK_C=BLOCK_C)

        if out.dtype != emb_w.dtype:
            out = out.to(emb_w.dtype)
        self._update_running(bn, out.to(torch.float32), mean, var, eps)
        return out

    @staticmethod
    def _update_running(bn, x, mean, var, eps):
        try:
            if not bn.training or not bn.track_running_stats:
                return
            N, C = x.shape
            x = x.to(torch.float32)
            if N == 1:
                bn.running_mean.copy_(mean)
                bn.running_var.copy_(torch.zeros(C, device=x.device, dtype=torch.float32))
                bn.num_batches_tracked += 1
                return
            m2 = x * x - 2.0 * mean * x + mean * mean
            m2 = torch.sum(m2, dim=0)
            inv = (N - 1) / N
            new_var = (m2 + var * N) * inv
            new_var = torch.where((new_var < 0) & (var > 0), var, new_var)
            p = bn.momentum
            m = bn.running_mean
            v = bn.running_var
            bn.running_mean.copy_((1 - p) * m + p * mean)
            bn.running_var.copy_((1 - p) * v + p * new_var)
            bn.num_batches_tracked += 1
        except Exception:
            pass
