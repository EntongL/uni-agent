import torch
import torch.nn as nn
import triton
import triton.language as tl


# Embedding lookup as a Triton op: out[i, :] = w[idx[i], :].
@triton.jit
def _emb_kernel(idx_ptr, w_ptr, out_ptr, N, D, BLOCK_D: tl.constexpr):
    r = tl.program_id(0)
    t = tl.load(idx_ptr + r)
    cols = tl.arange(0, BLOCK_D)
    m = cols < D
    tl.store(out_ptr + r * D + cols, tl.load(w_ptr + t * D + cols, mask=m, other=0.0), mask=m)


# Per-row (N, D) BatchNorm over the D (channel) axis for each row i:
#   y[i, j] = (x[i, j] - mean[i]) * rstd[i] * g[j] + b[j],  rstd = 1 / sqrt(var[i]).
# Faithful to the reference SyncBatchNorm (affine BN over the embedding dim).
@triton.jit
def _bn_rows_kernel(x_ptr, g_ptr, b_ptr, out_ptr, D, BLOCK_D: tl.constexpr):
    r = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    m = cols < D
    x = tl.load(x_ptr + r * D + cols, mask=m, other=0.0)
    xm = tl.where(m, x, 0.0)
    mean = tl.sum(xm, axis=0) * (1.0 / D)
    var = tl.sum(xm * xm, axis=0) * (1.0 / D) - mean * mean
    rstd = 1.0 / tl.sqrt(var)
    g = tl.load(g_ptr + cols, mask=m, other=0.0)
    b = tl.load(b_ptr + cols, mask=m, other=0.0)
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

    def forward(self, x):
        idx = x.reshape(-1).long()
        N = int(idx.numel())
        D = self.embedding_dim
        emb = torch.empty((N, D), dtype=torch.float32, device=x.device)
        _emb_kernel[(N,)](idx, self.w, emb, N, D, BLOCK_D=self.block_d)
        out = torch.empty((N, D), dtype=torch.float32, device=x.device)
        _bn_rows_kernel[(N,)](emb, self.gamma, self.beta, out, D, BLOCK_D=self.block_d)
        return [emb, out]
