import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _emb_add_kernel(
    W_ptr,        # embedding weight [num_embeddings, embedding_dim]
    AV_ptr,       # add_value [embedding_dim]
    idx_ptr,      # indices [batch, seq]
    OUT_ptr,      # output [batch, seq, embedding_dim]
    seq, dim,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)  # over batch*seq rows
    d_off = tl.arange(0, BLOCK_D)
    d_mask = d_off < dim

    idx = tl.load(idx_ptr + pid)
    # gather embedding row: W[idx, d]
    w = tl.load(W_ptr + idx * dim + d_off, mask=d_mask, other=0.0)
    av = tl.load(AV_ptr + d_off, mask=d_mask, other=0.0)
    res = w + av

    tl.store(OUT_ptr + pid * dim + d_off, res, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))
        self.embedding_dim = embedding_dim

    def forward(self, x, indices):
        indices = indices.contiguous()
        batch, seq = indices.shape
        dim = self.embedding_dim
        out = torch.empty((batch, seq, dim), device=indices.device, dtype=self.embedding.weight.dtype)

        BLOCK_D = triton.next_power_of_2(dim)
        grid = (batch * seq,)
        _emb_add_kernel[grid](
            self.embedding.weight, self.add_value, indices, out,
            seq, dim, BLOCK_D=BLOCK_D,
        )
        return out
