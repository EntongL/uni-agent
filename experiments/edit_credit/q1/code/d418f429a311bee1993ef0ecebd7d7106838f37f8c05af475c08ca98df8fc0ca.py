import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(
    emb_ptr,        # (num_embeddings, embedding_dim)
    x_ptr,          # (batch, seq)
    idx_ptr,        # (batch, index_dim)
    out_ptr,        # (batch, index_dim, embedding_dim)
    SEQ,            # sequence_length
    DIM,            # embedding_dim
    IDIM,           # index_dim
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)          # one program per (b, i) row
    b = pid // IDIM
    i = pid % IDIM

    tok = tl.load(x_ptr + b * SEQ + tl.load(idx_ptr + b * IDIM + i))

    offs_d = tl.arange(0, BLOCK_D)
    if BLOCK_D >= DIM:
        mask = offs_d < DIM
        vals = tl.load(emb_ptr + tok * DIM + offs_d, mask=mask)
        tl.store(out_ptr + pid * DIM + offs_d, vals, mask=mask)
    else:
        for start in range(0, DIM, BLOCK_D):
            offs = start + offs_d
            vals = tl.load(emb_ptr + tok * DIM + offs)
            tl.store(out_ptr + pid * DIM + offs, vals)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.index_dim = index_dim
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x, indices):
        B, S = x.shape
        IDIM = self.index_dim
        DIM = self.embedding_dim

        emb_w = self.embedding.weight  # (num_embeddings, embedding_dim)
        out = torch.empty((B, IDIM, DIM), device=x.device, dtype=emb_w.dtype)

        BLOCK_D = triton.next_power_of_2(DIM)
        grid = (B * IDIM,)
        _embedding_gather_kernel[grid](
            emb_w, x, indices, out,
            S, DIM, IDIM,
            BLOCK_D=BLOCK_D,
        )
        return out
