import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_clip_kernel(
    idx_ptr,
    emb_ptr,
    out_ptr,
    max_norm,
    N, D, NE,
    B_T: tl.constexpr,
    B_D: tl.constexpr,
):
    offs_t = tl.arange(0, B_T)
    offs_d = tl.arange(0, B_D)
    tmask = offs_t < N
    dm = (offs_d < D)[None, :]

    raw = tl.load(idx_ptr + offs_t, mask=tmask, other=0)
    idv = tl.where(tmask, raw, 0)
    idv = tl.minimum(idv, NE - 1)
    row = tl.load(emb_ptr + idv[:, None] * D + offs_d[None, :], mask=dm, other=0.0)

    val = tl.minimum(row, max_norm)

    tl.store(out_ptr + offs_t[:, None] * D + offs_d[None, :], val, mask=dm)


def _np2(n):
    n = max(1, int(n))
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.max_norm = float(max_norm)
        self.embedding = nn.Embedding(self.num_embeddings, self.embedding_dim)

    def forward(self, x):
        xf = x.reshape(-1)
        emb = self.embedding.weight
        N = int(xf.shape[0])
        D = self.embedding_dim
        NE = self.num_embeddings
        out = torch.empty((N, D), device=xf.device, dtype=emb.dtype)
        if N > 0:
            B_T = min(_np2(N), 1024)
            B_D = min(_np2(D), 1024)
            _embedding_clip_kernel[(1,)](
                xf, emb, out, self.max_norm, N, D, NE,
                B_T=B_T, B_D=B_D,
            )
        return out.reshape(list(x.shape) + [D])


if __name__ == "__main__":
    pass
