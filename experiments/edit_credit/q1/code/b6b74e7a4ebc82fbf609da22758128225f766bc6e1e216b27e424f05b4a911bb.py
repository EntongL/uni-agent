import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_kernel(x_ptr, out_ptr, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
    vals = tl.abs(vals)
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        emb = self.embedding(x)
        n_elem = emb.numel()
        out = torch.empty_like(emb)
        BLOCK = 1024
        grid = (triton.cdiv(n_elem, BLOCK),)
        _abs_kernel[grid](emb, out, n_elem, BLOCK=BLOCK)
        return out
