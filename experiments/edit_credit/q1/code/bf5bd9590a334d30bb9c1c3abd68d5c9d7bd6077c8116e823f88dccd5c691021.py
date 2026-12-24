import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused embedding lookup + per-row (N, D) BatchNorm in one Triton kernel.
#   idx    : (N,) int64 token ids
#   w      : (V, D) float32 embedding weight rows
#   gamma  : (D,) float32 BN scale
#   beta   : (D,) float32 BN shift
#   out    : (N, D) float32
# For each row i, the D embedding values are read directly from weight row
# idx[i]; mean/variance are reduced over the D axis (per row, matching the
# reference SyncBatchNorm reduction over the embedding/channel axis), then
# normalized with gamma/beta.
@triton.jit
def _emb_bn_kernel(idx_ptr, w_ptr, gamma_ptr, beta_ptr, out_ptr,
                   N, D, eps, inv_D, BLOCK_D: tl.constexpr):
    r = tl.program_id(0)
    tok = tl.load(idx_ptr + r)
    cols = tl.arange(0, BLOCK_D)
    m = cols < D
    x = tl.load(w_ptr + tok * D + cols, mask=m, other=0.0)
    xm = tl.where(m, x, 0.0)
    s1 = tl.sum(xm, axis=0)
    s2 = tl.sum(xm * xm, axis=0)
    mean = s1 * inv_D
    var = s2 * inv_D - mean * mean
    rstd = tl.rsqrt(var + eps)
    g = tl.load(gamma_ptr + cols, mask=m, other=0.0)
    b = tl.load(beta_ptr + cols, mask=m, other=0.0)
    y = (x - mean) * rstd * g + b
    tl.store(out_ptr + r * D + cols, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.sync_batch_norm_dim = int(sync_batch_norm_dim)

        self.register_buffer("w", torch.empty(self.num_embeddings, self.embedding_dim, dtype=torch.float32))
        self.register_buffer("gamma", torch.empty(self.sync_batch_norm_dim, dtype=torch.float32))
        self.register_buffer("beta", torch.empty(self.sync_batch_norm_dim, dtype=torch.float32))

        self.block_d = self.embedding_dim
        self.eps = 1e-05
        self.inv_d = 1.0 / float(self.embedding_dim)

    def forward(self, x):
        idx = x.reshape(-1).long()
        N = int(idx.numel())
        D = self.embedding_dim
        out = torch.empty((N, D), dtype=torch.float32, device=x.device)
        _emb_bn_kernel[(N,)](idx, self.w, self.gamma, self.beta, out,
                             N, D, self.eps, self.inv_d, BLOCK_D=self.block_d)
        return out
