import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    weight_ptr,          # (num_embeddings, embedding_dim)
    indices_ptr,         # (seq_len,) int64
    out_ptr,             # (seq_len, embedding_dim)
    embedding_dim,
    seq_len,
    BLOCK_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = tl.load(indices_ptr + pid)
    offs = tl.arange(0, BLOCK_DIM)
    mask = offs < embedding_dim
    base = weight_ptr + idx * embedding_dim
    vals = tl.load(base + offs, mask=mask)
    vals = tl.abs(vals)
    out_offs = pid * embedding_dim + offs
    tl.store(out_ptr + out_offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x = x.contiguous()
        seq_len = x.numel()
        embedding_dim = self.embedding_dim
        weight = self.embedding.weight
        out = torch.empty(
            (seq_len, embedding_dim),
            dtype=weight.dtype,
            device=weight.device,
        )
        BLOCK_DIM = triton.next_power_of_2(embedding_dim)
        _embedding_abs_kernel[(seq_len,)](
            weight,
            x,
            out,
            embedding_dim,
            seq_len,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
