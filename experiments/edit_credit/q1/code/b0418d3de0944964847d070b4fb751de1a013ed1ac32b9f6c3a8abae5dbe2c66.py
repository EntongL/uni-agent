import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    emb_ptr,          # *fp32 [num_embeddings, embedding_dim]
    idx_ptr,          # *int64 [M]
    out_ptr,          # *fp32 [M, embedding_dim]
    embedding_dim,
):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)

    offs = tl.arange(0, 128)
    mask = offs < embedding_dim

    src = emb_ptr + idx * embedding_dim + offs
    vals = tl.load(src, mask=mask)
    vals = tl.abs(vals)
    dst = out_ptr + row * embedding_dim + offs
    tl.store(dst, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        emb = self.embedding.weight
        x = x.contiguous()
        M = x.numel()
        out = torch.empty((M, self.embedding_dim), dtype=emb.dtype, device=emb.device)
        _embedding_abs_kernel[(M,)](emb, x, out, self.embedding_dim)
        return out
