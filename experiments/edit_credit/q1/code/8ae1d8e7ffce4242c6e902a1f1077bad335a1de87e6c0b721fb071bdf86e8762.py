import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_relu_kernel(idx_ptr, w_ptr, out_ptr,
                           embedding_dim,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < embedding_dim
    base = idx.to(tl.int64) * embedding_dim
    vals = tl.load(w_ptr + base + offs, mask=mask)
    vals = tl.maximum(vals, 0.0)
    out_base = row.to(tl.int64) * embedding_dim
    tl.store(out_ptr + out_base + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_num, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(embedding_num, embedding_dim)
        self._embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        emb_dim = self._embedding_dim
        x = x.contiguous()
        N = x.shape[0]
        out = torch.empty((N, emb_dim), device=x.device, dtype=weight.dtype)
        BLOCK_SIZE = triton.next_power_of_2(emb_dim)
        _embedding_relu_kernel[(N,)](x, weight, out, emb_dim, BLOCK_SIZE=BLOCK_SIZE)
        return out
