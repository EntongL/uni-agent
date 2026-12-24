import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel 1: gather / embedding lookup.
#   idx : (N,) int64 token ids
#   emb : (V, D) float32 weight rows
#   embout : (N, D) float32
# ---------------------------------------------------------------------------
@triton.jit
def _emb_gather_kernel(idx_ptr, emb_ptr, out_ptr, N, D, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    tok = tl.load(idx_ptr + row)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    v = tl.load(emb_ptr + tok * D + cols, mask=mask, other=0.0)
    tl.store(out_ptr + row * D + cols, v, mask=mask)


# ---------------------------------------------------------------------------
# Kernel 2: per-row (N, D) BatchNorm reduce + normalize.
#   mean/var over the D (channel) axis for each row; gamma/beta over D.
# ---------------------------------------------------------------------------
@triton.jit
def _bn_rows_kernel(x_ptr, gamma_ptr, beta_ptr, out_ptr, N, D,
                    eps, inv_eps, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    x = tl.load(x_ptr + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    xm = tl.where(mask, x, 0.0)
    s = tl.sum(xm, axis=0)
    s2 = tl.sum(xm * xm, axis=0)
    mean = s * inv_eps
    var = s2 * inv_eps - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = tl.rsqrt(var + eps)
    g = tl.load(gamma_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(beta_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (x - mean) * rstd * g + b
    tl.store(out_ptr + row * D + cols, y, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.sync_batch_norm_dim = int(sync_batch_norm_dim)

        self.register_buffer("emb_weight", torch.empty(self.num_embeddings, self.embedding_dim, dtype=torch.float32))
        self.register_buffer("bn_weight", torch.empty(self.sync_batch_norm_dim, dtype=torch.float32))
        self.register_buffer("bn_bias", torch.empty(self.sync_batch_norm_dim, dtype=torch.float32))

        self._block_d = _next_pow2(self.embedding_dim)
        self._inv_eps = 1.0 / float(self.embedding_dim)
        self._eps = 1e-5

    def forward(self, x):
        x = x.long()
        N = int(x.numel())
        D = self.embedding_dim

        embout = torch.empty((N, D), dtype=torch.float32, device=x.device)
        _emb_gather_kernel[(N,)](x, self.emb_weight, embout, N, D, BLOCK_D=self._block_d)

        out = torch.empty((N, D), dtype=torch.float32, device=x.device)
        _bn_rows_kernel[(N,)](embout, self.bn_weight, self.bn_bias, out,
                              N, D, self._eps, self._inv_eps, BLOCK_D=self._block_d)
        return out
