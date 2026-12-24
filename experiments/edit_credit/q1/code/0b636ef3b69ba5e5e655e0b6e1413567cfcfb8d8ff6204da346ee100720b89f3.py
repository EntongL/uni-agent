import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_lookup_kernel(
    emb_ptr,
    idx_ptr,
    out_ptr,
    embedding_dim,
    seq_len,
    BLOCK_DIM: tl.constexpr,
):
    # Each program handles one sequence position (one row of the output).
    pos = tl.program_id(0)
    if pos < seq_len:
        idx = tl.load(idx_ptr + pos)
        cols = tl.arange(0, BLOCK_DIM)
        mask = cols < embedding_dim
        vals = tl.load(emb_ptr + idx * embedding_dim + cols, mask=mask, other=0.0)
        tl.store(out_ptr + pos * embedding_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        idx = x.reshape(-1)
        seq_len = idx.numel()
        embedding_dim = self.embedding_dim
        weight = self.embedding.weight

        out = torch.empty((seq_len, embedding_dim), dtype=weight.dtype, device=weight.device)
        _embedding_lookup_kernel[(seq_len,)](
            weight, idx, out, embedding_dim, seq_len,
            BLOCK_DIM=embedding_dim,
        )
        return out
