import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _egc(wt, ids, op, mxp, N, E, BE: tl.constexpr):
    r = tl.program_id(0)
    c = tl.arange(0, BE)
    cm = c < E
    idv = tl.load(ids + r)
    off = idv * E + c
    val = tl.load(wt + off, mask=cm, other=0.0)
    mx = tl.load(mxp)
    w = tl.where(val > mx, mx, val)
    tl.store(op + off, w, mask=cm)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.emb = nn.Embedding(num_embeddings, embedding_dim)
        self.max_norm = float(max_norm)
        self.register_buffer('mx', torch.tensor([float(max_norm)], dtype=torch.float32))

    def forward(self, x):
        w = self.emb.weight
        ids = x.reshape(-1)
        N = int(ids.numel())
        E = self.emb.embedding_dim
        out = torch.empty((N, E), device=x.device, dtype=w.dtype)
        BE = 1 << (E - 1).bit_length()
        _egc[(N,)](w, ids, out, self.mx, N, E, BE=BE)
        return out.reshape(x.shape + (E,))
