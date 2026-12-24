import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_transpose_kernel(
    weight_ptr,          # *f32 [num_embeddings, D]  (nn.Embedding.weight)
    idx_ptr,             # *i64 [N]                  (token ids, flattened)
    out_ptr,             # *f32 [D, N]               (transposed result)
    N,                   # number of token positions
    D,                   # embedding dim
    BD: tl.constexpr,    # block over D (rows of out)
    BN: tl.constexpr,    # block over N (cols of out)
):
    pid_d = tl.program_id(0)
    pid_n = tl.program_id(1)

    d_offs = pid_d * BD + tl.arange(0, BD)     # [BD]
    n_offs = pid_n * BN + tl.arange(0, BN)     # [BN]

    d_mask = d_offs < D                        # [BD]
    n_mask = n_offs < N                        # [BN]
    mask2d = d_mask[:, None] & n_mask[None, :]

    # token id for each column n
    idx_n64 = tl.load(idx_ptr + n_offs, mask=n_mask, other=0).to(tl.int64)  # [BN]

    # gather weight[token, d] at token*D + d ; token varies over n, d over d
    addr_w = idx_n64[None, :] * D + d_offs[:, None]               # [BD, BN]
    vals = tl.load(weight_ptr + addr_w, mask=mask2d, other=0.0)   # [BD, BN]

    # out[d, n] at d*N + n
    addr_o = d_offs[:, None].to(tl.int64) * N + n_offs[None, :]
    tl.store(out_ptr + addr_o, vals, mask=mask2d)


def _next_pow2_ge(v):
    """smallest power of two >= v, v >= 1 (pure python, no builtin clamp)."""
    p = 1
    while p < v:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        # Identical submodule / param path (embedding.weight) as reference so the
        # evaluator can share/copy the same random weights between the two models.
        self.embedding = nn.Embedding(self.num_embeddings, self.embedding_dim)

    def forward(self, x):
        w = self.embedding.weight                       # [num_embeddings, D]
        xflat = x.reshape(-1)
        D = int(w.shape[1])
        N = int(xflat.numel())
        dev = w.device

        out = torch.empty((D, N), device=dev, dtype=w.dtype)
        if N == 0 or D == 0:
            return out

        # row-tile BD: next pow2 of D, clamped into [16, 128] by comparison only
        BD = _next_pow2_ge(D)
        if BD > 128:
            BD = 128
        if BD < 16:
            BD = 16

        # col-tile BN: start at 32, shrink if the 2-D grid would overflow coreDim
        BN = 32
        gd = (D + BD - 1) // BD
        gn = (N + BN - 1) // BN
        while gd * gn > 65535 and BN > 1:
            BN = BN // 2
            gn = (N + BN - 1) // BN

        grid = (gd, gn)
        _emb_transpose_kernel[grid](w, xflat, out, N, D, BD=BD, BN=BN)
        return out
