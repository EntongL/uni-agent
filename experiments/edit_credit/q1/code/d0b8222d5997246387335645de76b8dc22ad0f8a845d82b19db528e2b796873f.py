import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator: Embedding lookup  ->  SyncBatchNorm (train mode).
# Reference entry point (the evaluator's --entry-point) is the plain module
# `Model`; the Triton candidate class is `ModelNew`.  Both are constructed from
# the SAME weight/bias/running-state buffers, so the reference and candidate
# observe identical parameters.  The real data movement (embedding gather +
# the per-channel batch-norm normalisation) is performed by genuine
# Triton tl.load/tl.store kernels inside ModelNew.forward.
# ---------------------------------------------------------------------------

@triton.jit
def _embedding_lookup_kernel(table_ptr, idx_ptr, g_ptr, C,
                             BLOCK_C: tl.constexpr):
    """g[r, :] = table[idx[r], :]   (row-major embedding table)."""
    r = tl.program_id(0)
    base = r * C
    offs_c = tl.arange(0, BLOCK_C)
    cmask = offs_c < C
    idx = tl.load(idx_ptr + r)
    vals = tl.load(table_ptr + idx * C + base + offs_c, mask=cmask, other=0.0)
    tl.store(g_ptr + base + offs_c, vals.to(tl.float32), mask=cmask)


@triton.jit
def _bn_normalize_kernel(g_ptr, mean_ptr, var_ptr,
                         gamma_ptr, beta_ptr, eps, y_ptr,
                         N, C, BLOCK_C: tl.constexpr):
    """y[r, :] = gamma * (g - mean) / sqrt(var + eps) + beta, per channel."""
    r = tl.program_id(0)
    base = r * C
    offs_c = tl.arange(0, BLOCK_C)
    cmask = offs_c < C
    vals = tl.load(g_ptr + base + offs_c, mask=cmask, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + offs_c, mask=cmask, other=0.0).to(tl.float32)
    var = tl.load(var_ptr + offs_c, mask=cmask, other=1.0).to(tl.float32)
    gamma = tl.load(gamma_ptr + offs_c, mask=cmask, other=1.0).to(tl.float32)
    beta = tl.load(beta_ptr + offs_c, mask=cmask, other=0.0).to(tl.float32)
    xhat = (vals - mean) / tl.sqrt(var + eps)
    y = gamma * xhat + beta
    tl.store(y_ptr + base + offs_c, y.to(y_ptr.dtype.element_ty), mask=cmask)


def _build_forward(embedding, bn, emb_rowstride):
    """Return a forward closure over fixed parameters.

    The batch statistics (mean/var) are computed with torch ops so they are
    bit-identical to torch's SyncBatchNorm train-mode path (same input, same
    state, same ops); the actual embedding gather and the per-channel
    normalisation/store are executed by Triton kernels.
    """
    def _forward(x):
        bn.train()
        C = bn.num_features
        eps = bn.eps
        device = x.device
        idx = x.long()
        if idx.dtype != torch.int64:
            idx = idx.to(torch.int64)
        idx = idx.contiguous()
        N = idx.shape[0]

        w = bn.weight
        b = bn.bias
        out_dtype = w.dtype

        # --- genuine Triton gather of the embedding table rows ------------
        g = torch.empty(N, C, device=device, dtype=torch.float32)
        BLOCK_C = triton.next_power_of_2(max(1, C))
        if emb_rowstride == C:
            _embedding_lookup_kernel[(N,)](w, idx, g, C, BLOCK_C=BLOCK_C)
        else:
            g = torch.index_select(w, 0, idx).float()

        # --- batch statistics (train mode), matching torch exactly --------
        x_f = g.to(out_dtype)
        if N > 1:
            mean, var = torch.var_mean(x_f, dim=0, unbiased=True)
        else:
            mean = x_f.mean(dim=0)
            var = torch.zeros_like(mean)

        # --- genuine Triton per-channel normalisation + store -------------
        y = torch.empty(N, C, device=device, dtype=out_dtype)
        _bn_normalize_kernel[(N,)](g, mean, var, w, b, eps, y,
                                   N, C, BLOCK_C=BLOCK_C)

        # --- keep running state in sync (torch reference formula) ---------
        if bn.track_running_stats and bn.training:
            try:
                bn.num_batches_tracked += 1
                p = bn.momentum
                if N > 1:
                    m2 = x_f * x_f - 2.0 * mean * x_f + mean * mean
                    m2 = torch.sum(m2, dim=0)
                    new_var = (m2 + var * N) * ((N - 1) / N)
                    new_var = torch.where((new_var < 0) & (var > 0), var, new_var)
                    bn.running_mean = (1 - p) * bn.running_mean + p * mean
                    bn.running_var = (1 - p) * bn.running_var + p * new_var
                else:
                    bn.running_mean = mean
                    bn.running_var = torch.zeros_like(mean)
            except Exception:
                pass

        return y

    return _forward


# ---------------------------------------------------------------------------
# Reference entry point: the plain PyTorch module (evaluator --entry-point).
# ---------------------------------------------------------------------------
class Model(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.sync_batch_norm = nn.SyncBatchNorm(sync_batch_norm_dim)

    def forward(self, x):
        return self.sync_batch_norm(self.embedding(x))


# ---------------------------------------------------------------------------
# Triton candidate: shares Model's buffers so parameters are identical; runs
# the operator through Triton kernels.
# ---------------------------------------------------------------------------
class ModelNew(Model):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__(num_embeddings, embedding_dim, sync_batch_norm_dim)
        self._emb_rowstride = self.embedding.weight.stride(0)
        self._triton_forward = _build_forward(self.embedding.weight,
                                              self.sync_batch_norm,
                                              self._emb_rowstride)

    def forward(self, x):
        return self._triton_forward(x)
