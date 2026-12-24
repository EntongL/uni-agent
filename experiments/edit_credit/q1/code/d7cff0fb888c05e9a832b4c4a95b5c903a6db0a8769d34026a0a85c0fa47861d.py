import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_tanh_gather(W, x, out, D, M, ROWS_PER_PROG, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * ROWS_PER_PROG

    p_offs = tl.arange(0, ROWS_PER_PROG)
    d_offs = tl.arange(0, BLOCK_SIZE)
    pmask = p_offs < M
    dmask = d_offs < D

    ids = tl.load(x + base + p_offs, mask=pmask, other=0).to(tl.int64)
    wptrs = W + ids[:, None] * D + d_offs[None, :]
    lm = pmask[:, None] & dmask[None, :]
    v = tl.load(wptrs, mask=lm, other=0.0).to(tl.float32)

    e = tl.exp(v)
    t = ((e - 1.0) / (e + 1.0)).to(W.dtype.element_ty)

    optrs = out + (base + p_offs)[:, None] * D + d_offs[None, :]
    tl.store(optrs, t, mask=lm)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, input_length: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_length = input_length
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.embedding.weight
        dev = x.device
        dt = weight.dtype
        B = x.shape[0]
        L = self.input_length
        D = self.embedding_dim
        M = B * L
        out = torch.empty((B, L, D), device=dev, dtype=dt)
        ids = x.reshape(-1).contiguous()
        BLOCK = triton.next_power_of_2(D)
        RP = max(1, (M + BLOCK - 1) // BLOCK)
        G = (M + RP - 1) // RP
        _emb_tanh_gather[(G,)](weight, ids, out, D, M, RP, BLOCK_SIZE=BLOCK)
        return out
